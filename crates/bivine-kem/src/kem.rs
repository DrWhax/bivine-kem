//! BiVine-KEM: Unstructured Post-Quantum Key Encapsulation Mechanism
//! from Bipartite Secret Subspace (Oil-and-Vinegar) and MinRank,
//! hardened to IND-CCA2 in the QROM via the Fujisaki-Okamoto transform (FO^{⊥/}).

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::field::{
    Fp, SharedSecret, ZeroizingBytes, ct_eq_bytes, ct_select_32_mask, zeroize_bytes, zeroize_fp,
    zeroize_u32,
};
use crate::linalg::Matrix;
use crate::params::{ENCAPS_SEED_BYTES, KEYGEN_SEED_BYTES, Params, REJ_SEED_BYTES};
#[cfg(feature = "std")]
use crate::rng::{RngError, os_random_96};
use crate::simd::{axpy_u32, dot_fp};
use crate::xof::{Shake128, Shake128x2, Shake128x4, Shake256, shake256_32};

/// Compressed Public Key: `(params, pk_seed, R_0 .. R_{K-1})`.
///
/// The `(L_i, P_i, Q_i)` blocks are uniformly unstructured and expanded on-the-fly
/// from `pk_seed` via SHAKE128 (zero algebraic structure).
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
///
/// Fields are crate-private. Build a key only with `keygen*` or `PublicKey::from_bytes`, so
/// every key passes validation.
pub struct PublicKey {
    pub(crate) params: Params,
    pub(crate) pk_seed: [u8; 32],
    /// Flattened `K` matrices of size `o x o` (total length `K * o * o`).
    pub(crate) r_blocks: Vec<Fp>,
}

impl PublicKey {
    /// Parameter set of this key.
    #[inline]
    pub fn params(&self) -> Params {
        self.params
    }

    /// Seed that expands to the `(L_i, P_i, Q_i)` blocks.
    #[inline]
    pub fn pk_seed(&self) -> &[u8; 32] {
        &self.pk_seed
    }

    /// Flattened `R_0 .. R_{K-1}` blocks (`K * o * o` elements).
    #[inline]
    pub fn r_blocks(&self) -> &[Fp] {
        &self.r_blocks
    }
}

/// Secret Key containing the secret bipartite subspaces `O_L = [S_L; I_o]`,
/// `O_R = [S_R; I_o]`, rejection seed `s_rej`, and cached public key + hash.
///
/// Intentionally does NOT implement `Clone` to prevent accidental duplication of
/// secret material in RAM, and automatically zeroizes all secret fields (`s_l`,
/// `s_r`, `s_rej`) on `Drop` using volatile writes.
#[must_use]
///
/// Fields are crate-private. Build a key only with `keygen*` or `SecretKey::from_bytes`, so
/// `pk`, `pk_hash` and the trapdoor always agree.
pub struct SecretKey {
    pub(crate) params: Params,
    pub(crate) s_l: Matrix, // v x o
    pub(crate) s_r: Matrix, // v x o
    pub(crate) s_rej: [u8; REJ_SEED_BYTES],
    pub(crate) pk: PublicKey,
    pub(crate) pk_hash: [u8; 32],
}

impl SecretKey {
    /// Parameter set of this key.
    #[inline]
    pub fn params(&self) -> Params {
        self.params
    }

    /// Public key cached in this secret key.
    #[inline]
    pub fn public_key(&self) -> &PublicKey {
        &self.pk
    }

    /// `SHAKE256("BiVine-PKHASH" || pk)`.
    #[inline]
    pub fn pk_hash(&self) -> &[u8; 32] {
        &self.pk_hash
    }

    /// Secret trapdoor block `S_L` (`v x o`). Read-only. Use it only for tests and analysis.
    #[inline]
    pub fn s_l(&self) -> &Matrix {
        &self.s_l
    }

    /// Secret trapdoor block `S_R` (`v x o`). Read-only. Use it only for tests and analysis.
    #[inline]
    pub fn s_r(&self) -> &Matrix {
        &self.s_r
    }
}

impl SecretKey {
    /// Crate-internal explicit copy used only by `ExpandedSecretKey::from_secret_key`.
    pub(crate) fn clone_internal(&self) -> Self {
        Self {
            params: self.params,
            s_l: self.s_l.clone(),
            s_r: self.s_r.clone(),
            s_rej: self.s_rej,
            pk: self.pk.clone(),
            pk_hash: self.pk_hash,
        }
    }
}

impl fmt::Debug for SecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretKey")
            .field("params", &self.params.name)
            .field("s_l", &"[REDACTED]")
            .field("s_r", &"[REDACTED]")
            .field("s_rej", &"[REDACTED]")
            .field("pk_hash", &self.pk_hash)
            .finish()
    }
}

impl Drop for SecretKey {
    fn drop(&mut self) {
        for slot in &mut self.s_l.data {
            // SAFETY: valid mutable reference to Copy Fp(u8) element
            unsafe { core::ptr::write_volatile(slot, Fp::ZERO) };
        }
        for slot in &mut self.s_r.data {
            unsafe { core::ptr::write_volatile(slot, Fp::ZERO) };
        }
        for b in &mut self.s_rej {
            unsafe { core::ptr::write_volatile(b, 0u8) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Pure single-matrix KEM Ciphertext: `C = sum_i r_i M_i + E ∈ F_251^{n x n}`
/// (v2: `r ∈ F_251^K` is the message directly; zero auxiliary 32-byte mask `d`!).
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ciphertext {
    pub c: Matrix, // n x n
}

/// Optional pre-expanded Public Key storing all `K` unstructured matrices `M_0..M_{K-1}`
/// in RAM (~1.6 MB on BiVine-KEM-128 v2) to eliminate 100% of XOF expansion during
/// high-throughput server/daemon `encaps_expanded` and `decaps_expanded`.
/// Internal fields are private to prevent key/matrix desynchronization.
#[must_use]
#[derive(Clone, Debug)]
pub struct ExpandedPublicKey {
    params: Params,
    pk_hash: [u8; 32],
    ms: Vec<Matrix>, // K matrices of size n x n
}

/// Optional pre-expanded Secret Key pairing `SecretKey` with its pre-expanded `M_0..M_{K-1}`
/// matrices for zero-XOF constant-time `decaps_expanded`. Intentionally not `Clone`;
/// internal fields are private so `sk` and `epk` cannot be desynchronized.
#[must_use]
pub struct ExpandedSecretKey {
    sk: SecretKey,
    epk: ExpandedPublicKey,
}

impl fmt::Debug for ExpandedSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExpandedSecretKey")
            .field("sk", &self.sk)
            .field("ms_count", &self.epk.ms.len())
            .finish()
    }
}

impl PublicKey {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.params.pk_bytes());
        out.push(self.params.id);
        out.extend_from_slice(&self.pk_seed);
        out.extend(self.r_blocks.iter().map(|x| x.value()));
        out
    }

    pub fn from_bytes(params: Params, bytes: &[u8]) -> Option<Self> {
        if !params.validate() || bytes.len() != params.pk_bytes() || bytes[0] != params.id {
            return None;
        }
        let mut pk_seed = [0u8; 32];
        pk_seed.copy_from_slice(&bytes[1..33]);
        let mut r_blocks = Vec::with_capacity(params.k * params.o * params.o);
        for &b in &bytes[33..] {
            r_blocks.push(Fp::from_canonical(b)?);
        }
        Some(Self {
            params,
            pk_seed,
            r_blocks,
        })
    }

    pub fn hash(&self) -> [u8; 32] {
        let raw = self.to_bytes();
        shake256_32(b"BiVine-PKHASH", &[&raw])
    }

    #[inline]
    pub fn r_block_slice(&self, idx: usize) -> &[Fp] {
        let sz = self.params.o * self.params.o;
        &self.r_blocks[idx * sz..(idx + 1) * sz]
    }
}

impl SecretKey {
    /// Serialize the secret key into canonical bytes (`params.sk_bytes()`), wrapped in
    /// `ZeroizingBytes` so serialized secret material is automatically scrubbed on `Drop`.
    pub fn to_bytes(&self) -> ZeroizingBytes {
        let mut out = Vec::with_capacity(self.params.sk_bytes());
        out.push(self.params.id);
        out.extend(self.s_l.data.iter().map(|x| x.value()));
        out.extend(self.s_r.data.iter().map(|x| x.value()));
        out.extend_from_slice(&self.s_rej);
        out.extend_from_slice(&self.pk.to_bytes());
        ZeroizingBytes::new(out)
    }

    /// Deserialize a secret key, validating parameter invariants, length, parameter ID,
    /// canonical F_251 entries, AND full bipartite trapdoor consistency `O_L^T M_idx O_R == 0`
    /// across all `K` forms against the embedded public key.
    pub fn from_bytes(params: Params, bytes: &[u8]) -> Option<Self> {
        if !params.validate() || bytes.len() != params.sk_bytes() || bytes[0] != params.id {
            return None;
        }
        let v = params.v();
        let o = params.o;
        let vo = v * o;
        let mut pos = 1usize;
        let mut s_l = Matrix::from_bytes(v, o, &bytes[pos..pos + vo])?;
        pos += vo;
        let Some(mut s_r) = Matrix::from_bytes(v, o, &bytes[pos..pos + vo]) else {
            s_l.zeroize();
            return None;
        };
        pos += vo;
        let mut s_rej = [0u8; REJ_SEED_BYTES];
        s_rej.copy_from_slice(&bytes[pos..pos + REJ_SEED_BYTES]);
        pos += REJ_SEED_BYTES;
        let Some(pk) = PublicKey::from_bytes(params, &bytes[pos..]) else {
            s_l.zeroize();
            s_r.zeroize();
            zeroize_bytes(&mut s_rej);
            return None;
        };
        let pk_hash = pk.hash();

        // Verify full bipartite trapdoor consistency across ALL K forms:
        // R_idx == -((S_L^T L_idx + Q_idx) S_R + S_L^T P_idx) for every idx in 0..K.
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
        let mut sl_t = s_l.transpose();
        let mut sr_t = s_r.transpose();
        let mut tmp_ov = vec![Fp::ZERO; o * v];
        let mut acc_v = vec![0u32; v];
        let mut acc_o = vec![0u32; o];
        let mut r_calc = vec![Fp::ZERO; o * o];
        let mut diff_acc: u8 = 0;

        let mut check_one = |idx: usize, lb: &[Fp], pb: &[Fp], qb: &[Fp]| {
            for i in 0..o {
                let sl_row = sl_t.row(i);
                let q_row = &qb[i * v..(i + 1) * v];
                for j in 0..v {
                    acc_v[j] = q_row[j].value() as u32;
                }
                for t in 0..v {
                    axpy_u32(&mut acc_v, sl_row[t].value(), &lb[t * v..(t + 1) * v]);
                }
                for j in 0..v {
                    tmp_ov[i * v + j] = Fp::from_u32(acc_v[j]);
                }
            }
            for i in 0..o {
                let tmp_row = &tmp_ov[i * v..(i + 1) * v];
                let sl_row = sl_t.row(i);
                acc_o.fill(0);
                for t in 0..v {
                    axpy_u32(&mut acc_o, sl_row[t].value(), &pb[t * o..(t + 1) * o]);
                }
                for j in 0..o {
                    let dot = dot_fp(tmp_row, sr_t.row(j));
                    r_calc[i * o + j] = -(dot + Fp::from_u32(acc_o[j]));
                }
            }
            let r_exp = pk.r_block_slice(idx);
            for c in 0..(o * o) {
                diff_acc |= r_calc[c].value() ^ r_exp[c].value();
            }
        };

        let mut idx = 0;
        while idx + 3 < params.k {
            expand_public_blocks_x4(
                params,
                &pk.pk_seed,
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
            expand_public_blocks(params, &pk.pk_seed, idx, &mut l[0], &mut p[0], &mut q[0]);
            check_one(idx, &l[0], &p[0], &q[0]);
            idx += 1;
        }

        let consistent = diff_acc == 0;
        sl_t.zeroize();
        sr_t.zeroize();
        zeroize_fp(&mut tmp_ov);
        zeroize_u32(&mut acc_v);
        zeroize_u32(&mut acc_o);
        zeroize_fp(&mut r_calc);
        if !consistent {
            s_l.zeroize();
            s_r.zeroize();
            zeroize_bytes(&mut s_rej);
            return None;
        }

        Some(Self {
            params,
            s_l,
            s_r,
            s_rej,
            pk,
            pk_hash,
        })
    }
}

/// Generate a fresh randomized BiVine-KEM keypair using OS CSPRNG entropy.
#[cfg(feature = "std")]
pub fn keygen(params: Params) -> Result<(PublicKey, SecretKey), RngError> {
    let mut seed = os_random_96()?;
    let pair = keygen_deterministic(params, &seed);
    zeroize_bytes(&mut seed);
    Ok(pair)
}

/// Randomized Encapsulation drawing a fresh 768-bit (96-byte) seed from the OS CSPRNG.
#[cfg(feature = "std")]
pub fn encaps(pk: &PublicKey) -> Result<(Ciphertext, SharedSecret), RngError> {
    let mut m = os_random_96()?;
    let out = encaps_deterministic(pk, &m);
    zeroize_bytes(&mut m);
    Ok(out)
}

impl Ciphertext {
    pub fn to_bytes(&self) -> Vec<u8> {
        self.c.to_bytes()
    }

    pub fn from_bytes(params: Params, bytes: &[u8]) -> Option<Self> {
        if !params.validate() || bytes.len() != params.ct_bytes() {
            return None;
        }
        let c = Matrix::from_bytes(params.n, params.n, bytes)?;
        Some(Self { c })
    }
}

impl ExpandedPublicKey {
    /// Expand all `K` public matrices `M_0..M_{K-1}` once via 4-way SIMD `Shake128x4`
    /// (true 4-lane AVX2 on `x86_64`, 2x ARMv8.2-A hardware SHA3 on `aarch64`),
    /// automatically parallelized across CPU cores via zero-dependency `std::thread::scope`
    /// when `std` is enabled and `K >= 64`. 100% bit-exact to sequential expansion.
    pub fn from_pk(pk: &PublicKey) -> Self {
        let params = pk.params;
        assert!(params.validate(), "invalid BiVine-KEM parameter set");
        let n = params.n;
        let v = params.v();
        let o = params.o;

        let expand_range = |start: usize, end: usize| -> Vec<Matrix> {
            let mut out = Vec::with_capacity(end - start);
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
            let assemble = |lb: &[Fp], pb: &[Fp], qb: &[Fp], r_blk: &[Fp]| -> Matrix {
                let mut m = Matrix::zeros(n, n);
                for row in 0..v {
                    let dst = m.row_mut(row);
                    dst[..v].copy_from_slice(&lb[row * v..(row + 1) * v]);
                    dst[v..].copy_from_slice(&pb[row * o..(row + 1) * o]);
                }
                for row in 0..o {
                    let dst = m.row_mut(v + row);
                    dst[..v].copy_from_slice(&qb[row * v..(row + 1) * v]);
                    dst[v..].copy_from_slice(&r_blk[row * o..(row + 1) * o]);
                }
                m
            };

            let mut idx = start;
            while idx + 3 < end {
                expand_public_blocks_x4(
                    params,
                    &pk.pk_seed,
                    [idx, idx + 1, idx + 2, idx + 3],
                    &mut l,
                    &mut p,
                    &mut q,
                );
                for lane in 0..4 {
                    out.push(assemble(&l[lane], &p[lane], &q[lane], pk.r_block_slice(idx + lane)));
                }
                idx += 4;
            }
            while idx < end {
                expand_public_blocks(params, &pk.pk_seed, idx, &mut l[0], &mut p[0], &mut q[0]);
                out.push(assemble(&l[0], &p[0], &q[0], pk.r_block_slice(idx)));
                idx += 1;
            }
            out
        };

        #[cfg(feature = "parallel")]
        let ms = {
            let nthreads = effective_threads(params.k);
            if nthreads > 1 {
                let chunk = chunk_4aligned(params.k, nthreads);
                let mut ms = Vec::with_capacity(params.k);
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(nthreads);
                    let mut start = 0;
                    while start < params.k {
                        let end = core::cmp::min(start + chunk, params.k);
                        let f = &expand_range;
                        handles.push(s.spawn(move || f(start, end)));
                        start = end;
                    }
                    for h in handles {
                        ms.extend(h.join().expect("ExpandedPublicKey worker panicked"));
                    }
                });
                ms
            } else {
                expand_range(0, params.k)
            }
        };

        #[cfg(not(feature = "parallel"))]
        let ms = expand_range(0, params.k);

        Self {
            params,
            pk_hash: pk.hash(),
            ms,
        }
    }

    #[inline]
    pub fn params(&self) -> Params {
        self.params
    }

    #[inline]
    pub fn pk_hash(&self) -> &[u8; 32] {
        &self.pk_hash
    }

    #[inline]
    pub fn ms_len(&self) -> usize {
        self.ms.len()
    }

    #[inline]
    pub(crate) fn ms_slice(&self) -> &[Matrix] {
        &self.ms
    }
}

impl ExpandedSecretKey {
    /// Pre-expand the public matrices associated with `sk` for zero-XOF `decaps_expanded`.
    pub fn from_secret_key(sk: &SecretKey) -> Self {
        let epk = ExpandedPublicKey::from_pk(&sk.pk);
        Self {
            sk: sk.clone_internal(),
            epk,
        }
    }

    #[inline]
    pub fn params(&self) -> Params {
        self.sk.params
    }

    #[inline]
    pub fn pk_hash(&self) -> &[u8; 32] {
        &self.sk.pk_hash
    }

    #[inline]
    pub fn sk(&self) -> &SecretKey {
        &self.sk
    }
}

/// Expand the public unstructured blocks `(L_i, P_i, Q_i)` for form index `idx`
/// from `pk_seed` using domain-separated FIPS-202 SHAKE128 (rate 168B, matching FIPS 203).
pub fn expand_public_blocks(
    params: Params,
    pk_seed: &[u8; 32],
    idx: usize,
    l_buf: &mut [Fp],
    p_buf: &mut [Fp],
    q_buf: &mut [Fp],
) {
    let v = params.v();
    let o = params.o;
    debug_assert_eq!(l_buf.len(), v * v);
    debug_assert_eq!(p_buf.len(), v * o);
    debug_assert_eq!(q_buf.len(), o * v);

    let mut xof = Shake128::new();
    xof.update(b"BiVine2-PUB");
    xof.update(&[params.id]);
    xof.update(pk_seed);
    xof.update(&(idx as u32).to_le_bytes());
    xof.squeeze_fp_public(l_buf);
    xof.squeeze_fp_public(p_buf);
    xof.squeeze_fp_public(q_buf);
}

/// 2-way parallel expansion of public blocks `(L_i, P_i, Q_i)` for `idx0` and `idx1`
/// simultaneously via `Shake128x2` (ARMv8.2-A hardware SHA3 `EOR3`/`RAX1`/`XAR`/`BCAX`,
/// 168-byte rate). 100% bit-exact to two `expand_public_blocks` calls.
#[allow(clippy::too_many_arguments)]
pub fn expand_public_blocks_x2(
    params: Params,
    pk_seed: &[u8; 32],
    idx0: usize,
    idx1: usize,
    l0: &mut [Fp],
    p0: &mut [Fp],
    q0: &mut [Fp],
    l1: &mut [Fp],
    p1: &mut [Fp],
    q1: &mut [Fp],
) {
    let mut in0 = [0u8; 48];
    let mut in1 = [0u8; 48];
    in0[..11].copy_from_slice(b"BiVine2-PUB");
    in0[11] = params.id;
    in0[12..44].copy_from_slice(pk_seed);
    in0[44..48].copy_from_slice(&(idx0 as u32).to_le_bytes());

    in1[..11].copy_from_slice(b"BiVine2-PUB");
    in1[11] = params.id;
    in1[12..44].copy_from_slice(pk_seed);
    in1[44..48].copy_from_slice(&(idx1 as u32).to_le_bytes());

    let mut x2 = Shake128x2::new_absorbed_short(&in0, &in1);
    x2.squeeze_fp_public_both(l0, l1);
    x2.squeeze_fp_public_both(p0, p1);
    x2.squeeze_fp_public_both(q0, q1);
}

/// 4-way parallel expansion of public blocks `(L_i, P_i, Q_i)` for 4 form indices
/// simultaneously via `Shake128x4` (true 4-lane AVX2 SIMD Keccak on `x86_64`,
/// 2x ARMv8.2-A hardware SHA3 on `aarch64`). 100% bit-exact to 4 `expand_public_blocks` calls.
pub fn expand_public_blocks_x4(
    params: Params,
    pk_seed: &[u8; 32],
    idxs: [usize; 4],
    l: &mut [Vec<Fp>; 4],
    p: &mut [Vec<Fp>; 4],
    q: &mut [Vec<Fp>; 4],
) {
    let mut ins = [[0u8; 48]; 4];
    for lane in 0..4 {
        ins[lane][..11].copy_from_slice(b"BiVine2-PUB");
        ins[lane][11] = params.id;
        ins[lane][12..44].copy_from_slice(pk_seed);
        ins[lane][44..48].copy_from_slice(&(idxs[lane] as u32).to_le_bytes());
    }
    let mut x4 = Shake128x4::new_absorbed_short([&ins[0], &ins[1], &ins[2], &ins[3]]);
    let [l0, l1, l2, l3] = l;
    x4.squeeze_fp_public_4([l0.as_mut_slice(), l1.as_mut_slice(), l2.as_mut_slice(), l3.as_mut_slice()]);
    let [p0, p1, p2, p3] = p;
    x4.squeeze_fp_public_4([p0.as_mut_slice(), p1.as_mut_slice(), p2.as_mut_slice(), p3.as_mut_slice()]);
    let [q0, q1, q2, q3] = q;
    x4.squeeze_fp_public_4([q0.as_mut_slice(), q1.as_mut_slice(), q2.as_mut_slice(), q3.as_mut_slice()]);
}

/// Deterministically generate a BiVine-KEM keypair from a 96-byte master seed
/// `seed = pk_seed_in (32B) || sk_seed (64B)`.
///
/// `pk_seed` is derived solely from `seed[0..32]` via `"BiVine-PKSEED"`, completely decoupling
/// the published `pk_seed` from the 512-bit secret seed `sk_seed = seed[32..96]` (blocking
/// 1-hash Grover and multi-user preimage attacks against `pk_seed`). Secret material
/// `(s_rej, S_L, S_R)` is derived from `SHAKE256("BiVine-KEYGEN" || id || pk_seed || sk_seed)`.
pub fn keygen_deterministic(params: Params, seed: &[u8; KEYGEN_SEED_BYTES]) -> (PublicKey, SecretKey) {
    assert!(params.validate(), "invalid BiVine-KEM parameter set");
    let v = params.v();
    let o = params.o;

    // Derive public pk_seed solely from seed[0..32], then derive secret material from
    // 512-bit sk_seed = seed[32..96] salted with pk_seed.
    let pk_seed = shake256_32(b"BiVine-PKSEED", &[&[params.id], &seed[..32]]);
    let mut xof = Shake256::new();
    xof.update(b"BiVine-KEYGEN");
    xof.update(&[params.id]);
    xof.update(&pk_seed);
    xof.update(&seed[32..]);

    let s_rej = xof.squeeze_96();

    let mut sl_data = vec![Fp::ZERO; v * o];
    let mut sr_data = vec![Fp::ZERO; v * o];
    xof.squeeze_fp_secret_ct(&mut sl_data);
    xof.squeeze_fp_secret_ct(&mut sr_data);

    let s_l = Matrix::from_vec(v, o, sl_data);
    let s_r = Matrix::from_vec(v, o, sr_data);
    let mut sl_t = s_l.transpose(); // o x v
    let mut sr_t = s_r.transpose(); // o x v

    // Compute R_i = -((S_L^T * L_i + Q_i) * S_R + S_L^T * P_i) for i = 0..K
    // Uses 4-way SIMD `expand_public_blocks_x4` (AVX2 4-lane on x86_64, 2x ARMv8.2 SHA3 on aarch64),
    // automatically parallelized across CPU cores via zero-dependency `std::thread::scope` when
    // `std` is enabled and `K >= 64`. 100% bit-exact to sequential execution; every worker scrubs
    // its own scratch buffers before returning.
    let mut r_blocks = vec![Fp::ZERO; params.k * o * o];

    let process_range = |start: usize, count: usize, r_chunk: &mut [Fp]| {
        let end = start + count;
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
        let mut tmp_ov = vec![Fp::ZERO; o * v];
        let mut acc_v = vec![0u32; v];
        let mut acc_o = vec![0u32; o];

        let process_one = |l_buf: &[Fp],
                           p_buf: &[Fp],
                           q_buf: &[Fp],
                           tmp_ov: &mut [Fp],
                           acc_v: &mut [u32],
                           acc_o: &mut [u32],
                           r_out: &mut [Fp]| {
            for i in 0..o {
                let sl_row = sl_t.row(i);
                let q_row = &q_buf[i * v..(i + 1) * v];
                for j in 0..v {
                    acc_v[j] = q_row[j].value() as u32;
                }
                for t in 0..v {
                    axpy_u32(acc_v, sl_row[t].value(), &l_buf[t * v..(t + 1) * v]);
                }
                let out_row = &mut tmp_ov[i * v..(i + 1) * v];
                for j in 0..v {
                    out_row[j] = Fp::from_u32(acc_v[j]);
                }
            }
            for i in 0..o {
                let tmp_row = &tmp_ov[i * v..(i + 1) * v];
                let sl_row = sl_t.row(i);
                acc_o.fill(0);
                for t in 0..v {
                    axpy_u32(acc_o, sl_row[t].value(), &p_buf[t * o..(t + 1) * o]);
                }
                let out_row = &mut r_out[i * o..(i + 1) * o];
                for j in 0..o {
                    let dot = dot_fp(tmp_row, sr_t.row(j));
                    out_row[j] = -(dot + Fp::from_u32(acc_o[j]));
                }
            }
        };

        let mut idx = start;
        while idx + 3 < end {
            expand_public_blocks_x4(
                params,
                &pk_seed,
                [idx, idx + 1, idx + 2, idx + 3],
                &mut l_b,
                &mut p_b,
                &mut q_b,
            );
            for lane in 0..4 {
                let local = (idx - start) + lane;
                process_one(
                    &l_b[lane],
                    &p_b[lane],
                    &q_b[lane],
                    &mut tmp_ov,
                    &mut acc_v,
                    &mut acc_o,
                    &mut r_chunk[local * o * o..(local + 1) * o * o],
                );
            }
            idx += 4;
        }
        while idx < end {
            expand_public_blocks(params, &pk_seed, idx, &mut l_b[0], &mut p_b[0], &mut q_b[0]);
            let local = idx - start;
            process_one(
                &l_b[0],
                &p_b[0],
                &q_b[0],
                &mut tmp_ov,
                &mut acc_v,
                &mut acc_o,
                &mut r_chunk[local * o * o..(local + 1) * o * o],
            );
            idx += 1;
        }

        zeroize_fp(&mut tmp_ov);
        zeroize_u32(&mut acc_v);
        zeroize_u32(&mut acc_o);
    };

    #[cfg(feature = "parallel")]
    {
        let nthreads = effective_threads(params.k);
        if nthreads > 1 {
            let chunk_forms = chunk_4aligned(params.k, nthreads);
            let chunk_elems = chunk_forms * o * o;
            let pr = &process_range;
            std::thread::scope(|s| {
                let mut start = 0;
                for r_chunk in r_blocks.chunks_mut(chunk_elems) {
                    let count = core::cmp::min(chunk_forms, params.k - start);
                    let st = start;
                    s.spawn(move || pr(st, count, r_chunk));
                    start += count;
                }
            });
        } else {
            process_range(0, params.k, &mut r_blocks);
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        process_range(0, params.k, &mut r_blocks);
    }

    // Scrub transposed secret copies from heap before returning
    sl_t.zeroize();
    sr_t.zeroize();

    let pk = PublicKey {
        params,
        pk_seed,
        r_blocks,
    };
    let pk_hash = pk.hash();
    let sk = SecretKey {
        params,
        s_l,
        s_r,
        s_rej,
        pk: pk.clone(),
        pk_hash,
    };
    (pk, sk)
}

/// Derive the `K`-element message vector `r ∈ F_251^K` from a 96-byte (768-bit) encapsulation seed.
fn ct_derive_r_from_seed(params: Params, pk_hash: &[u8; 32], seed: &[u8; ENCAPS_SEED_BYTES]) -> Vec<Fp> {
    let mut xof = Shake256::new();
    xof.update(b"BiVine2-R");
    xof.update(&[params.id]);
    xof.update(pk_hash);
    xof.update(seed);
    let mut r = vec![Fp::ZERO; params.k];
    xof.squeeze_fp_secret_ct(&mut r);
    r
}

/// 100% fixed-schedule, branchless 1-shot noise factor derivation `(U, V)` directly from `r`:
/// `(U, V) = SHAKE256("BiVine2-E" || id || pk_hash || r_bytes)` (`E = U * V^T`, rank `<= r_E`).
pub(crate) fn ct_derive_e_factors(
    params: Params,
    pk_hash: &[u8; 32],
    r_bytes: &[u8],
) -> (Matrix, Matrix) {
    let mut xof = Shake256::new();
    xof.update(b"BiVine2-E");
    xof.update(&[params.id]);
    xof.update(pk_hash);
    xof.update(r_bytes);

    let mut u_data = vec![Fp::ZERO; params.n * params.r_e];
    xof.squeeze_fp_secret_ct(&mut u_data);
    let u = Matrix::from_vec(params.n, params.r_e, u_data);

    let mut v_data = vec![Fp::ZERO; params.n * params.r_e];
    xof.squeeze_fp_secret_ct(&mut v_data);
    let v = Matrix::from_vec(params.n, params.r_e, v_data);

    (u, v)
}

/// Runtime ceiling on worker threads spawned by `feature = "parallel"`.
/// `0` = automatic (`std::thread::available_parallelism()`), `1` = force single-threaded
/// (recommended inside multi-tenant servers handling concurrent requests), `N` = cap at `N`.
static MAX_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Configure the maximum number of internal worker threads (`0` = automatic, `1` = single-threaded).
/// Safe to call at startup in multi-tenant server deployments to avoid thread oversubscription.
#[inline]
pub fn set_max_threads(max: usize) {
    MAX_THREADS.store(max, Ordering::Relaxed);
}

/// Read the current runtime worker-thread ceiling (`0` = automatic, `1` = single-threaded).
#[inline]
pub fn max_threads() -> usize {
    MAX_THREADS.load(Ordering::Relaxed)
}

/// Effective worker thread count for zero-dependency `std::thread::scope` parallelism.
/// Depends ONLY on public parameter `k`, runtime `max_threads()`, and host core count
/// (never secrets); returns `1` for small parameter sets (`k < 64`).
#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn effective_threads(k: usize) -> usize {
    if k < 64 {
        return 1;
    }
    let cap = MAX_THREADS.load(Ordering::Relaxed);
    if cap == 1 {
        return 1;
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let capped = if cap == 0 { avail } else { avail.min(cap) };
    capped.min(k / 16).max(1)
}

/// Compute a 4-aligned per-worker chunk size `>= ceil(k / nthreads)` without hardware division
/// so the entire compiled library remains 100% free of `div`/`idiv`/`udiv`/`sdiv`.
#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn chunk_4aligned(k: usize, nthreads: usize) -> usize {
    let mut c = 4usize;
    while c.saturating_mul(nthreads) < k {
        c += 4;
    }
    c
}

/// Stream-compute `sum_{i=0}^{K-1} r[i] * M_i` over F_251 using 4-way SIMD
/// (`expand_public_blocks_x4`: AVX2 4-lane on x86_64, 2x ARMv8.2 SHA3 on aarch64) + SIMD `axpy_u32`,
/// automatically parallelized across CPU cores via `std::thread::scope` when `std` is enabled and `K >= 64`.
pub(crate) fn compute_linear_combination(pk: &PublicKey, r: &[Fp]) -> Matrix {
    let params = pk.params;
    let n = params.n;
    let v = params.v();
    let o = params.o;
    assert_eq!(r.len(), params.k);

    let accum_range = |start: usize, end: usize| -> Vec<u32> {
        let mut acc = vec![0u32; n * n];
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

        let accum_one = |acc: &mut [u32], ri: u8, l_buf: &[Fp], p_buf: &[Fp], q_buf: &[Fp], r_blk: &[Fp]| {
            for row in 0..v {
                let dst = &mut acc[row * n..(row + 1) * n];
                axpy_u32(&mut dst[..v], ri, &l_buf[row * v..(row + 1) * v]);
                axpy_u32(&mut dst[v..], ri, &p_buf[row * o..(row + 1) * o]);
            }
            for row in 0..o {
                let dst = &mut acc[(v + row) * n..(v + row + 1) * n];
                axpy_u32(&mut dst[..v], ri, &q_buf[row * v..(row + 1) * v]);
                axpy_u32(&mut dst[v..], ri, &r_blk[row * o..(row + 1) * o]);
            }
        };

        let mut idx = start;
        while idx + 3 < end {
            expand_public_blocks_x4(
                params,
                &pk.pk_seed,
                [idx, idx + 1, idx + 2, idx + 3],
                &mut l_b,
                &mut p_b,
                &mut q_b,
            );
            for lane in 0..4 {
                let k_i = idx + lane;
                accum_one(&mut acc, r[k_i].value(), &l_b[lane], &p_b[lane], &q_b[lane], pk.r_block_slice(k_i));
            }
            idx += 4;
        }
        while idx < end {
            expand_public_blocks(params, &pk.pk_seed, idx, &mut l_b[0], &mut p_b[0], &mut q_b[0]);
            accum_one(&mut acc, r[idx].value(), &l_b[0], &p_b[0], &q_b[0], pk.r_block_slice(idx));
            idx += 1;
        }
        acc
    };

    #[cfg(feature = "parallel")]
    let mut acc = {
        let nthreads = effective_threads(params.k);
        if nthreads > 1 {
            let chunk = chunk_4aligned(params.k, nthreads);
            let mut total = vec![0u32; n * n];
            let f = &accum_range;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(nthreads);
                let mut start = 0;
                while start < params.k {
                    let end = core::cmp::min(start + chunk, params.k);
                    handles.push(s.spawn(move || f(start, end)));
                    start = end;
                }
                for h in handles {
                    let mut part = h.join().expect("Encaps worker panicked");
                    for i in 0..(n * n) {
                        total[i] += part[i];
                    }
                    zeroize_u32(&mut part);
                }
            });
            total
        } else {
            accum_range(0, params.k)
        }
    };

    #[cfg(not(feature = "parallel"))]
    let mut acc = accum_range(0, params.k);

    let data: Vec<Fp> = acc.iter().map(|&x| Fp::from_u32(x)).collect();
    zeroize_u32(&mut acc);
    Matrix::from_vec(n, n, data)
}

/// Fused single-pass computation of BOTH `sum_i r1[i] * M_i` and `sum_i r2[i] * M_i`
/// using 4-way SIMD (`expand_public_blocks_x4`) + SIMD `axpy_u32`, automatically
/// parallelized across CPU cores via `std::thread::scope` when `std` is enabled and `K >= 64`.
pub(crate) fn compute_two_linear_combinations(pk: &PublicKey, r1: &[Fp], r2: &[Fp]) -> (Matrix, Matrix) {
    let params = pk.params;
    let n = params.n;
    let v = params.v();
    let o = params.o;
    assert_eq!(r1.len(), params.k);
    assert_eq!(r2.len(), params.k);

    let accum_range = |start: usize, end: usize| -> (Vec<u32>, Vec<u32>) {
        let mut acc1 = vec![0u32; n * n];
        let mut acc2 = vec![0u32; n * n];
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

        let accum_both = |acc1: &mut [u32],
                          acc2: &mut [u32],
                          c1: u8,
                          c2: u8,
                          l_buf: &[Fp],
                          p_buf: &[Fp],
                          q_buf: &[Fp],
                          r_blk: &[Fp]| {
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
        };

        let mut idx = start;
        while idx + 3 < end {
            expand_public_blocks_x4(
                params,
                &pk.pk_seed,
                [idx, idx + 1, idx + 2, idx + 3],
                &mut l_b,
                &mut p_b,
                &mut q_b,
            );
            for lane in 0..4 {
                let k_i = idx + lane;
                accum_both(
                    &mut acc1,
                    &mut acc2,
                    r1[k_i].value(),
                    r2[k_i].value(),
                    &l_b[lane],
                    &p_b[lane],
                    &q_b[lane],
                    pk.r_block_slice(k_i),
                );
            }
            idx += 4;
        }
        while idx < end {
            expand_public_blocks(params, &pk.pk_seed, idx, &mut l_b[0], &mut p_b[0], &mut q_b[0]);
            accum_both(
                &mut acc1,
                &mut acc2,
                r1[idx].value(),
                r2[idx].value(),
                &l_b[0],
                &p_b[0],
                &q_b[0],
                pk.r_block_slice(idx),
            );
            idx += 1;
        }
        (acc1, acc2)
    };

    #[cfg(feature = "parallel")]
    let (mut acc1, mut acc2) = {
        let nthreads = effective_threads(params.k);
        if nthreads > 1 {
            let chunk = chunk_4aligned(params.k, nthreads);
            let mut total1 = vec![0u32; n * n];
            let mut total2 = vec![0u32; n * n];
            let f = &accum_range;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(nthreads);
                let mut start = 0;
                while start < params.k {
                    let end = core::cmp::min(start + chunk, params.k);
                    handles.push(s.spawn(move || f(start, end)));
                    start = end;
                }
                for h in handles {
                    let (mut p1, mut p2) = h.join().expect("Decaps Pass2 worker panicked");
                    for i in 0..(n * n) {
                        total1[i] += p1[i];
                        total2[i] += p2[i];
                    }
                    zeroize_u32(&mut p1);
                    zeroize_u32(&mut p2);
                }
            });
            (total1, total2)
        } else {
            accum_range(0, params.k)
        }
    };

    #[cfg(not(feature = "parallel"))]
    let (mut acc1, mut acc2) = accum_range(0, params.k);

    let m1 = Matrix::from_vec(n, n, acc1.iter().map(|&x| Fp::from_u32(x)).collect());
    let m2 = Matrix::from_vec(n, n, acc2.iter().map(|&x| Fp::from_u32(x)).collect());
    zeroize_u32(&mut acc1);
    zeroize_u32(&mut acc2);
    (m1, m2)
}

/// Fused single-pass shuffled computation of SIX linear combinations `sum_i r_s[i] * M_i`
/// (3 additive shares x 2 FO sides) in Fisher-Yates shuffled order `perm[0..K]` using 4-way SIMD
/// (`expand_public_blocks_x4`) + SIMD `axpy_u32`, keeping all 3 share accumulators strictly
/// barrier-separated for 2nd-order DPA + horizontal-template hiding (`AVA_VAN.5`).
#[allow(clippy::type_complexity)]
pub(crate) fn compute_six_linear_combinations_shuffled(
    pk: &PublicKey,
    perm: &[usize],
    r1: [&[Fp]; 3],
    r2: [&[Fp]; 3],
) -> ([Matrix; 3], [Matrix; 3]) {
    let params = pk.params;
    let n = params.n;
    let v = params.v();
    let o = params.o;
    assert_eq!(perm.len(), params.k);
    for s in 0..3 {
        assert_eq!(r1[s].len(), params.k);
        assert_eq!(r2[s].len(), params.k);
    }

    let accum_range = |start: usize, end: usize| -> ([Vec<u32>; 3], [Vec<u32>; 3]) {
        let mut a1 = [vec![0u32; n * n], vec![0u32; n * n], vec![0u32; n * n]];
        let mut a2 = [vec![0u32; n * n], vec![0u32; n * n], vec![0u32; n * n]];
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

        let accum_pair = |acc_a: &mut [u32],
                          acc_b: &mut [u32],
                          ca: u8,
                          cb: u8,
                          l_buf: &[Fp],
                          p_buf: &[Fp],
                          q_buf: &[Fp],
                          r_blk: &[Fp]| {
            for row in 0..v {
                let l_row = &l_buf[row * v..(row + 1) * v];
                let p_row = &p_buf[row * o..(row + 1) * o];
                let da = &mut acc_a[row * n..(row + 1) * n];
                axpy_u32(&mut da[..v], ca, l_row);
                axpy_u32(&mut da[v..], ca, p_row);
                let db = &mut acc_b[row * n..(row + 1) * n];
                axpy_u32(&mut db[..v], cb, l_row);
                axpy_u32(&mut db[v..], cb, p_row);
            }
            for row in 0..o {
                let q_row = &q_buf[row * v..(row + 1) * v];
                let r_row = &r_blk[row * o..(row + 1) * o];
                let da = &mut acc_a[(v + row) * n..(v + row + 1) * n];
                axpy_u32(&mut da[..v], ca, q_row);
                axpy_u32(&mut da[v..], ca, r_row);
                let db = &mut acc_b[(v + row) * n..(v + row + 1) * n];
                axpy_u32(&mut db[..v], cb, q_row);
                axpy_u32(&mut db[v..], cb, r_row);
            }
        };

        let mut idx = start;
        while idx + 3 < end {
            let ks = [perm[idx], perm[idx + 1], perm[idx + 2], perm[idx + 3]];
            expand_public_blocks_x4(params, &pk.pk_seed, ks, &mut l_b, &mut p_b, &mut q_b);
            for lane in 0..4 {
                let k_i = ks[lane];
                let r_blk = pk.r_block_slice(k_i);
                for s in 0..3 {
                    accum_pair(
                        &mut a1[s],
                        &mut a2[s],
                        r1[s][k_i].value(),
                        r2[s][k_i].value(),
                        &l_b[lane],
                        &p_b[lane],
                        &q_b[lane],
                        r_blk,
                    );
                    core::hint::black_box(&a1[s]);
                    core::hint::black_box(&a2[s]);
                }
            }
            idx += 4;
        }
        while idx < end {
            let k_i = perm[idx];
            expand_public_blocks(params, &pk.pk_seed, k_i, &mut l_b[0], &mut p_b[0], &mut q_b[0]);
            let r_blk = pk.r_block_slice(k_i);
            for s in 0..3 {
                accum_pair(
                    &mut a1[s],
                    &mut a2[s],
                    r1[s][k_i].value(),
                    r2[s][k_i].value(),
                    &l_b[0],
                    &p_b[0],
                    &q_b[0],
                    r_blk,
                );
                core::hint::black_box(&a1[s]);
                core::hint::black_box(&a2[s]);
            }
            idx += 1;
        }
        (a1, a2)
    };

    #[cfg(feature = "parallel")]
    let (mut a1, mut a2) = {
        let nthreads = effective_threads(params.k);
        if nthreads > 1 {
            let chunk = chunk_4aligned(params.k, nthreads);
            let mut t1 = [vec![0u32; n * n], vec![0u32; n * n], vec![0u32; n * n]];
            let mut t2 = [vec![0u32; n * n], vec![0u32; n * n], vec![0u32; n * n]];
            let f = &accum_range;
            std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(nthreads);
                let mut start = 0;
                while start < params.k {
                    let end = core::cmp::min(start + chunk, params.k);
                    handles.push(sc.spawn(move || f(start, end)));
                    start = end;
                }
                for h in handles {
                    let (mut p1, mut p2) = h.join().expect("MaskedDecaps Pass2 3-share worker panicked");
                    for s in 0..3 {
                        for i in 0..(n * n) {
                            t1[s][i] += p1[s][i];
                            t2[s][i] += p2[s][i];
                        }
                        core::hint::black_box(&t1[s]);
                        core::hint::black_box(&t2[s]);
                        zeroize_u32(&mut p1[s]);
                        zeroize_u32(&mut p2[s]);
                    }
                }
            });
            (t1, t2)
        } else {
            accum_range(0, params.k)
        }
    };

    #[cfg(not(feature = "parallel"))]
    let (mut a1, mut a2) = accum_range(0, params.k);

    let m1 = core::array::from_fn(|s| {
        let m = Matrix::from_vec(n, n, a1[s].iter().map(|&x| Fp::from_u32(x)).collect());
        core::hint::black_box(&m.data);
        m
    });
    let m2 = core::array::from_fn(|s| {
        let m = Matrix::from_vec(n, n, a2[s].iter().map(|&x| Fp::from_u32(x)).collect());
        core::hint::black_box(&m.data);
        m
    });
    for s in 0..3 {
        zeroize_u32(&mut a1[s]);
        zeroize_u32(&mut a2[s]);
    }
    (m1, m2)
}

/// Fused single-pass computation of FOUR linear combinations `sum_i r_s[i] * M_i`
/// (2 additive shares x 2 FO sides) using 4-way SIMD (`expand_public_blocks_x4`) +
/// SIMD `axpy_u32`, keeping share-0 accumulators (`r1_0, r2_0`) barrier-separated from
/// share-1 accumulators (`r1_1, r2_1`) so no register combines both shares of `r_hat`.
#[allow(dead_code)]
pub(crate) fn compute_four_linear_combinations(
    pk: &PublicKey,
    r1_0: &[Fp],
    r1_1: &[Fp],
    r2_0: &[Fp],
    r2_1: &[Fp],
) -> (Matrix, Matrix, Matrix, Matrix) {
    let params = pk.params;
    let n = params.n;
    let v = params.v();
    let o = params.o;
    assert_eq!(r1_0.len(), params.k);
    assert_eq!(r1_1.len(), params.k);
    assert_eq!(r2_0.len(), params.k);
    assert_eq!(r2_1.len(), params.k);

    let accum_range = |start: usize, end: usize| -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let mut a10 = vec![0u32; n * n];
        let mut a11 = vec![0u32; n * n];
        let mut a20 = vec![0u32; n * n];
        let mut a21 = vec![0u32; n * n];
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

        let accum_pair = |acc_a: &mut [u32],
                          acc_b: &mut [u32],
                          ca: u8,
                          cb: u8,
                          l_buf: &[Fp],
                          p_buf: &[Fp],
                          q_buf: &[Fp],
                          r_blk: &[Fp]| {
            for row in 0..v {
                let l_row = &l_buf[row * v..(row + 1) * v];
                let p_row = &p_buf[row * o..(row + 1) * o];
                let da = &mut acc_a[row * n..(row + 1) * n];
                axpy_u32(&mut da[..v], ca, l_row);
                axpy_u32(&mut da[v..], ca, p_row);
                let db = &mut acc_b[row * n..(row + 1) * n];
                axpy_u32(&mut db[..v], cb, l_row);
                axpy_u32(&mut db[v..], cb, p_row);
            }
            for row in 0..o {
                let q_row = &q_buf[row * v..(row + 1) * v];
                let r_row = &r_blk[row * o..(row + 1) * o];
                let da = &mut acc_a[(v + row) * n..(v + row + 1) * n];
                axpy_u32(&mut da[..v], ca, q_row);
                axpy_u32(&mut da[v..], ca, r_row);
                let db = &mut acc_b[(v + row) * n..(v + row + 1) * n];
                axpy_u32(&mut db[..v], cb, q_row);
                axpy_u32(&mut db[v..], cb, r_row);
            }
        };

        let mut idx = start;
        while idx + 3 < end {
            expand_public_blocks_x4(
                params,
                &pk.pk_seed,
                [idx, idx + 1, idx + 2, idx + 3],
                &mut l_b,
                &mut p_b,
                &mut q_b,
            );
            for lane in 0..4 {
                let k_i = idx + lane;
                let r_blk = pk.r_block_slice(k_i);
                accum_pair(&mut a10, &mut a20, r1_0[k_i].value(), r2_0[k_i].value(), &l_b[lane], &p_b[lane], &q_b[lane], r_blk);
                core::hint::black_box(&a10);
                core::hint::black_box(&a20);
                accum_pair(&mut a11, &mut a21, r1_1[k_i].value(), r2_1[k_i].value(), &l_b[lane], &p_b[lane], &q_b[lane], r_blk);
                core::hint::black_box(&a11);
                core::hint::black_box(&a21);
            }
            idx += 4;
        }
        while idx < end {
            expand_public_blocks(params, &pk.pk_seed, idx, &mut l_b[0], &mut p_b[0], &mut q_b[0]);
            let r_blk = pk.r_block_slice(idx);
            accum_pair(&mut a10, &mut a20, r1_0[idx].value(), r2_0[idx].value(), &l_b[0], &p_b[0], &q_b[0], r_blk);
            core::hint::black_box(&a10);
            core::hint::black_box(&a20);
            accum_pair(&mut a11, &mut a21, r1_1[idx].value(), r2_1[idx].value(), &l_b[0], &p_b[0], &q_b[0], r_blk);
            core::hint::black_box(&a11);
            core::hint::black_box(&a21);
            idx += 1;
        }
        (a10, a11, a20, a21)
    };

    #[cfg(feature = "parallel")]
    let (mut a10, mut a11, mut a20, mut a21) = {
        let nthreads = effective_threads(params.k);
        if nthreads > 1 {
            let chunk = chunk_4aligned(params.k, nthreads);
            let mut t10 = vec![0u32; n * n];
            let mut t11 = vec![0u32; n * n];
            let mut t20 = vec![0u32; n * n];
            let mut t21 = vec![0u32; n * n];
            let f = &accum_range;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(nthreads);
                let mut start = 0;
                while start < params.k {
                    let end = core::cmp::min(start + chunk, params.k);
                    handles.push(s.spawn(move || f(start, end)));
                    start = end;
                }
                for h in handles {
                    let (mut p10, mut p11, mut p20, mut p21) =
                        h.join().expect("MaskedDecaps Pass2 worker panicked");
                    for i in 0..(n * n) {
                        t10[i] += p10[i];
                        t20[i] += p20[i];
                    }
                    core::hint::black_box(&t10);
                    core::hint::black_box(&t20);
                    for i in 0..(n * n) {
                        t11[i] += p11[i];
                        t21[i] += p21[i];
                    }
                    zeroize_u32(&mut p10);
                    zeroize_u32(&mut p11);
                    zeroize_u32(&mut p20);
                    zeroize_u32(&mut p21);
                }
            });
            (t10, t11, t20, t21)
        } else {
            accum_range(0, params.k)
        }
    };

    #[cfg(not(feature = "parallel"))]
    let (mut a10, mut a11, mut a20, mut a21) = accum_range(0, params.k);

    let m10 = Matrix::from_vec(n, n, a10.iter().map(|&x| Fp::from_u32(x)).collect());
    let m20 = Matrix::from_vec(n, n, a20.iter().map(|&x| Fp::from_u32(x)).collect());
    core::hint::black_box(&m10.data);
    core::hint::black_box(&m20.data);
    let m11 = Matrix::from_vec(n, n, a11.iter().map(|&x| Fp::from_u32(x)).collect());
    let m21 = Matrix::from_vec(n, n, a21.iter().map(|&x| Fp::from_u32(x)).collect());
    zeroize_u32(&mut a10);
    zeroize_u32(&mut a11);
    zeroize_u32(&mut a20);
    zeroize_u32(&mut a21);
    (m10, m11, m20, m21)
}

/// Deterministic Encapsulation from a 96-byte (768-bit) random seed `m` (derives `r ∈ F_251^K`,
/// derives `E = U*V^T` directly from `r`, outputs pure single-matrix `ct = C`).
pub fn encaps_deterministic(pk: &PublicKey, m: &[u8; ENCAPS_SEED_BYTES]) -> (Ciphertext, SharedSecret) {
    let params = pk.params;
    assert!(params.validate(), "invalid BiVine-KEM parameter set");
    assert_eq!(
        pk.r_blocks.len(),
        params.k * params.o * params.o,
        "malformed PublicKey r_blocks length"
    );
    let pk_hash = pk.hash();
    let mut r = ct_derive_r_from_seed(params, &pk_hash, m);
    let mut r_bytes: Vec<u8> = r.iter().map(|x| x.value()).collect();
    let (mut u, mut v) = ct_derive_e_factors(params, &pk_hash, &r_bytes);

    let mut e = u.mul_rhs_transpose(&v); // E = U * V^T (rank <= r_E)
    let mut sum_rm = compute_linear_combination(pk, &r);
    let mut c_data = vec![Fp::ZERO; params.n * params.n];
    for i in 0..c_data.len() {
        c_data[i] = sum_rm.data[i] + e.data[i];
    }
    let c = Matrix::from_vec(params.n, params.n, c_data);
    let c_bytes = c.to_bytes();
    let ss = SharedSecret::new(shake256_32(
        b"BiVine2-SS",
        &[&[params.id], &pk_hash, &r_bytes, &c_bytes],
    ));

    zeroize_fp(&mut r);
    zeroize_bytes(&mut r_bytes);
    u.zeroize();
    v.zeroize();
    e.zeroize();
    sum_rm.zeroize();

    (Ciphertext { c }, ss)
}

/// Zero-XOF deterministic encapsulation using a pre-expanded `ExpandedPublicKey`
/// (100% bit-exact to `encaps_deterministic(&pk, m)`).
pub fn encaps_expanded_deterministic(
    epk: &ExpandedPublicKey,
    m: &[u8; ENCAPS_SEED_BYTES],
) -> (Ciphertext, SharedSecret) {
    let params = epk.params;
    assert_eq!(epk.ms.len(), params.k, "expanded public key matrix count mismatch");
    let n = params.n;
    let mut r = ct_derive_r_from_seed(params, &epk.pk_hash, m);
    let mut r_bytes: Vec<u8> = r.iter().map(|x| x.value()).collect();
    let (mut u, mut v) = ct_derive_e_factors(params, &epk.pk_hash, &r_bytes);

    let mut e = u.mul_rhs_transpose(&v);
    let mut acc = vec![0u32; n * n];
    for idx in 0..params.k {
        axpy_u32(&mut acc, r[idx].value(), &epk.ms[idx].data);
    }
    let mut c_data = vec![Fp::ZERO; n * n];
    for i in 0..(n * n) {
        c_data[i] = Fp::from_u32(acc[i]) + e.data[i];
    }
    let c = Matrix::from_vec(n, n, c_data);
    let c_bytes = c.to_bytes();
    let ss = SharedSecret::new(shake256_32(
        b"BiVine2-SS",
        &[&[params.id], &epk.pk_hash, &r_bytes, &c_bytes],
    ));

    zeroize_fp(&mut r);
    zeroize_bytes(&mut r_bytes);
    zeroize_u32(&mut acc);
    u.zeroize();
    v.zeroize();
    e.zeroize();

    (Ciphertext { c }, ss)
}

/// Zero-XOF randomized encapsulation using a pre-expanded `ExpandedPublicKey` + OS CSPRNG.
#[cfg(feature = "std")]
pub fn encaps_expanded(epk: &ExpandedPublicKey) -> Result<(Ciphertext, SharedSecret), RngError> {
    let mut m = os_random_96()?;
    let out = encaps_expanded_deterministic(epk, &m);
    zeroize_bytes(&mut m);
    Ok(out)
}

/// Constant-time FO^{⊥/} re-encryption check for v2 (`r` IS the message directly!):
/// computes `E_hat = C - sum_rm_hat`, derives `(U', V') = SHAKE256("BiVine2-E", id, pk_hash, r_hat)`,
/// and checks `U' * V'^T == E_hat` in constant time. Scrubs all intermediate buffers.
fn ct_verify_candidate_with_sum(
    sk: &SecretKey,
    ct: &Ciphertext,
    r_hat: &[Fp],
    sum_rm_hat: &Matrix,
) -> u8 {
    let params = sk.params;
    let mut e_hat_data = vec![Fp::ZERO; params.n * params.n];
    for i in 0..e_hat_data.len() {
        e_hat_data[i] = ct.c.data[i] - sum_rm_hat.data[i];
    }
    let mut e_hat = Matrix::from_vec(params.n, params.n, e_hat_data);
    let mut r_hat_bytes: Vec<u8> = r_hat.iter().map(|x| x.value()).collect();

    let (mut u_prime, mut v_prime) = ct_derive_e_factors(params, &sk.pk_hash, &r_hat_bytes);
    let mut e_prime = u_prime.mul_rhs_transpose(&v_prime);

    let mut e_prime_bytes = e_prime.to_bytes();
    let mut e_hat_bytes = e_hat.to_bytes();
    let e_eq = 0u8.wrapping_sub(ct_eq_bytes(&e_prime_bytes, &e_hat_bytes) as u8);

    e_hat.zeroize();
    e_prime.zeroize();
    u_prime.zeroize();
    v_prime.zeroize();
    zeroize_bytes(&mut r_hat_bytes);
    zeroize_bytes(&mut e_prime_bytes);
    zeroize_bytes(&mut e_hat_bytes);

    e_eq
}

/// Decapsulate ciphertext `ct` with 100% oblivious fixed-schedule dual-kernel recovery
/// and FO^{⊥/} implicit rejection, using a **fused 2-pass streaming XOF architecture**.
///
/// Unconditionally runs BOTH the right-kernel branch and left-kernel branch using
/// branchless constant-time Gauss–Jordan elimination and ARM NEON SIMD kernels:
/// - Pass 1 expands `(L_i, P_i, Q_i)` ONCE to assemble BOTH the right-kernel linear system
///   (`M_i * x_j`) and the left-kernel linear system (`y_j^T * M_i`).
/// - Both `(t*n) x K` systems are solved branchlessly via `Matrix::ct_solve_unique`.
/// - Pass 2 expands `(L_i, P_i, Q_i)` ONCE to reconstruct BOTH `sum r_hat1[i] M_i` and
///   `sum r_hat2[i] M_i` for constant-time FO^{⊥/} re-encryption verification.
///
/// This cuts public-key XOF expansion work in half (2 passes instead of 4) while
/// preserving 100% oblivious constant-time execution (zero early return, zero timing leak).
pub fn decaps(sk: &SecretKey, ct: &Ciphertext) -> SharedSecret {
    let params = sk.params;
    let n = params.n;
    let v = params.v();
    let o = params.o;
    let t = params.kernel_vecs_for_solve();

    let c_bytes = ct.c.to_bytes();
    let mut ss_rej = shake256_32(
        b"BiVine2-REJ",
        &[&[params.id], &sk.pk_hash, &sk.s_rej, &c_bytes],
    );

    if ct.c.rows != n || ct.c.cols != n || ct.c.data.len() != n * n {
        let out = SharedSecret::new(ss_rej);
        zeroize_bytes(&mut ss_rej);
        return out;
    }

    // Step 1: Compute Y = O_L^T * C * O_R (o x o) with zero-transpose NEON axpy_u32 + dot_fp
    let mut sl_t = sk.s_l.transpose(); // o x v
    let mut t_mat = Matrix::zeros(o, n);
    let mut acc_n = vec![0u32; n];
    for i in 0..o {
        let sl_row = sl_t.row(i);
        let c_bot_row = ct.c.row(v + i);
        for j in 0..n {
            acc_n[j] = c_bot_row[j].value() as u32;
        }
        for k_idx in 0..v {
            axpy_u32(&mut acc_n, sl_row[k_idx].value(), ct.c.row(k_idx));
        }
        let t_row = t_mat.row_mut(i);
        for j in 0..n {
            t_row[j] = Fp::from_u32(acc_n[j]);
        }
    }

    let mut sr_t = sk.s_r.transpose(); // o x v
    let mut y = Matrix::zeros(o, o);
    for i in 0..o {
        let t_row = t_mat.row(i);
        let y_row = y.row_mut(i);
        for j in 0..o {
            let dot = dot_fp(&t_row[..v], sr_t.row(j));
            y_row[j] = dot + t_row[v + j];
        }
    }

    // Step 2: Constant-time fixed-schedule right & left kernel extraction (t vectors each)
    let (ns_r, has_ker_r) = y.ct_right_nullspace_fixed(t);
    let mut yt = y.transpose();
    let (ns_l, has_ker_l) = yt.ct_right_nullspace_fixed(t);

    // Lift kernel vectors: x_j = O_R * w_j and y_j = O_L * z_j
    let mut xs: Vec<Vec<Fp>> = Vec::with_capacity(t);
    for w in &ns_r {
        let mut x = vec![Fp::ZERO; n];
        for row in 0..v {
            x[row] = dot_fp(sk.s_r.row(row), w);
        }
        x[v..n].copy_from_slice(w);
        xs.push(x);
    }
    let mut ys: Vec<Vec<Fp>> = Vec::with_capacity(t);
    for z in &ns_l {
        let mut yv = vec![Fp::ZERO; n];
        for row in 0..v {
            yv[row] = dot_fp(sk.s_l.row(row), z);
        }
        yv[v..n].copy_from_slice(z);
        ys.push(yv);
    }

    // Build RHS vectors for both branches:
    //   rhs_r = [C * x_0 ; ... ; C * x_{t-1}]
    //   rhs_l = [y_0^T * C ; ... ; y_{t-1}^T * C]
    let mut rhs_r = vec![Fp::ZERO; t * n];
    for (j, x) in xs.iter().enumerate() {
        for row in 0..n {
            rhs_r[j * n + row] = dot_fp(ct.c.row(row), x);
        }
    }
    let mut rhs_l = vec![Fp::ZERO; t * n];
    for (j, yv) in ys.iter().enumerate() {
        acc_n.fill(0);
        for row in 0..n {
            axpy_u32(&mut acc_n, yv[row].value(), ct.c.row(row));
        }
        for col in 0..n {
            rhs_l[j * n + col] = Fp::from_u32(acc_n[col]);
        }
    }

    // Step 3 (Fused XOF Pass 1): Build BOTH A_right and A_left in ONE 4-way SIMD pass over idx=0..K,
    // automatically parallelized across CPU cores via zero-dependency `std::thread::scope` when K >= 64.
    let tn = t * n;
    let mut a_right = Matrix::zeros(tn, params.k);
    let mut a_left = Matrix::zeros(tn, params.k);

    let build_cols_range = |start: usize, end: usize| -> (usize, usize, Vec<Fp>, Vec<Fp>) {
        let count = end - start;
        let mut cols_r = vec![Fp::ZERO; count * tn];
        let mut cols_l = vec![Fp::ZERO; count * tn];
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

        let fill_local = |local_idx: usize,
                          l_buf: &[Fp],
                          p_buf: &[Fp],
                          q_buf: &[Fp],
                          r_blk: &[Fp],
                          cols_r: &mut [Fp],
                          cols_l: &mut [Fp],
                          local_acc_n: &mut [u32]| {
            let cr = &mut cols_r[local_idx * tn..(local_idx + 1) * tn];
            let cl = &mut cols_l[local_idx * tn..(local_idx + 1) * tn];
            for (j, x) in xs.iter().enumerate() {
                let x_top = &x[..v];
                let x_bot = &x[v..];
                for row in 0..v {
                    let d1 = dot_fp(&l_buf[row * v..(row + 1) * v], x_top);
                    let d2 = dot_fp(&p_buf[row * o..(row + 1) * o], x_bot);
                    cr[j * n + row] = d1 + d2;
                }
                for row in 0..o {
                    let d1 = dot_fp(&q_buf[row * v..(row + 1) * v], x_top);
                    let d2 = dot_fp(&r_blk[row * o..(row + 1) * o], x_bot);
                    cr[j * n + v + row] = d1 + d2;
                }
            }
            for (j, yv) in ys.iter().enumerate() {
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
                    cl[j * n + col] = Fp::from_u32(local_acc_n[col]);
                }
            }
        };

        let mut idx = start;
        while idx + 3 < end {
            expand_public_blocks_x4(
                params,
                &sk.pk.pk_seed,
                [idx, idx + 1, idx + 2, idx + 3],
                &mut l_b,
                &mut p_b,
                &mut q_b,
            );
            for lane in 0..4 {
                let k_i = idx + lane;
                fill_local(
                    k_i - start,
                    &l_b[lane],
                    &p_b[lane],
                    &q_b[lane],
                    sk.pk.r_block_slice(k_i),
                    &mut cols_r,
                    &mut cols_l,
                    &mut local_acc_n,
                );
            }
            idx += 4;
        }
        while idx < end {
            expand_public_blocks(params, &sk.pk.pk_seed, idx, &mut l_b[0], &mut p_b[0], &mut q_b[0]);
            fill_local(
                idx - start,
                &l_b[0],
                &p_b[0],
                &q_b[0],
                sk.pk.r_block_slice(idx),
                &mut cols_r,
                &mut cols_l,
                &mut local_acc_n,
            );
            idx += 1;
        }
        zeroize_u32(&mut local_acc_n);
        (start, count, cols_r, cols_l)
    };

    let scatter_cols = |start: usize, count: usize, cols_r: &[Fp], cols_l: &[Fp], a_right: &mut Matrix, a_left: &mut Matrix| {
        for local in 0..count {
            let col = start + local;
            let cr = &cols_r[local * tn..(local + 1) * tn];
            let cl = &cols_l[local * tn..(local + 1) * tn];
            for row in 0..tn {
                a_right.set(row, col, cr[row]);
                a_left.set(row, col, cl[row]);
            }
        }
    };

    #[cfg(feature = "parallel")]
    {
        let nthreads = effective_threads(params.k);
        if nthreads > 1 {
            let chunk = chunk_4aligned(params.k, nthreads);
            let f = &build_cols_range;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(nthreads);
                let mut start = 0;
                while start < params.k {
                    let end = core::cmp::min(start + chunk, params.k);
                    handles.push(s.spawn(move || f(start, end)));
                    start = end;
                }
                for h in handles {
                    let (st, cnt, mut cr, mut cl) = h.join().expect("Decaps Pass1 worker panicked");
                    scatter_cols(st, cnt, &cr, &cl, &mut a_right, &mut a_left);
                    zeroize_fp(&mut cr);
                    zeroize_fp(&mut cl);
                }
            });
        } else {
            let (st, cnt, mut cr, mut cl) = build_cols_range(0, params.k);
            scatter_cols(st, cnt, &cr, &cl, &mut a_right, &mut a_left);
            zeroize_fp(&mut cr);
            zeroize_fp(&mut cl);
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let (st, cnt, mut cr, mut cl) = build_cols_range(0, params.k);
        scatter_cols(st, cnt, &cr, &cl, &mut a_right, &mut a_left);
        zeroize_fp(&mut cr);
        zeroize_fp(&mut cl);
    }

    // Step 4: Branchless constant-time Gauss–Jordan solves for both branches
    let (mut r_hat1, solve_ok1) = Matrix::ct_solve_unique(&a_right, &rhs_r);
    let (mut r_hat2, solve_ok2) = Matrix::ct_solve_unique(&a_left, &rhs_l);

    // Step 5 (Fused XOF Pass 2): Reconstruct BOTH sum r_hat1[i] M_i and sum r_hat2[i] M_i ONCE
    let (mut sum1, mut sum2) = compute_two_linear_combinations(&sk.pk, &r_hat1, &r_hat2);
    let fo_ok1 = ct_verify_candidate_with_sum(sk, ct, &r_hat1, &sum1);
    let fo_ok2 = ct_verify_candidate_with_sum(sk, ct, &r_hat2, &sum2);

    let ok1 = has_ker_r & solve_ok1 & fo_ok1;
    let ok2 = has_ker_l & solve_ok2 & fo_ok2;

    // Constant-time select `r_sel` directly (v2: `r` IS the message!) using explicit u8 mask
    let ok1_m = core::hint::black_box(ok1);
    let mut r_sel_bytes = vec![0u8; params.k];
    for i in 0..params.k {
        r_sel_bytes[i] = Fp::ct_select(r_hat1[i], r_hat2[i], ok1_m).value();
    }
    let any_ok_mask = ok1 | ok2;

    let mut ss_ok = shake256_32(
        b"BiVine2-SS",
        &[&[params.id], &sk.pk_hash, &r_sel_bytes, &c_bytes],
    );
    let mut out_bytes = ct_select_32_mask(&ss_ok, &ss_rej, any_ok_mask);
    let out = SharedSecret::new(out_bytes);
    zeroize_bytes(&mut out_bytes);

    // Zeroize all decapsulation scratch buffers (including transposed secret copies!)
    sl_t.zeroize();
    sr_t.zeroize();
    y.zeroize();
    yt.zeroize();
    t_mat.zeroize();
    a_right.zeroize();
    a_left.zeroize();
    sum1.zeroize();
    sum2.zeroize();
    zeroize_u32(&mut acc_n);
    zeroize_fp(&mut r_hat1);
    zeroize_fp(&mut r_hat2);
    zeroize_fp(&mut rhs_r);
    zeroize_fp(&mut rhs_l);
    for mut x in xs {
        zeroize_fp(&mut x);
    }
    for mut yv in ys {
        zeroize_fp(&mut yv);
    }
    for mut w in ns_r {
        zeroize_fp(&mut w);
    }
    for mut z in ns_l {
        zeroize_fp(&mut z);
    }
    zeroize_bytes(&mut r_sel_bytes);
    zeroize_bytes(&mut ss_ok);
    zeroize_bytes(&mut ss_rej);

    out
}

/// Zero-XOF constant-time decapsulation using a pre-expanded `ExpandedSecretKey`
/// (100% bit-exact to `decaps(&esk.sk, ct)`, ~4-6x faster for server/daemon deployments!).
pub fn decaps_expanded(esk: &ExpandedSecretKey, ct: &Ciphertext) -> SharedSecret {
    let sk = &esk.sk;
    let params = sk.params;
    assert_eq!(esk.epk.ms.len(), params.k, "expanded secret key matrix count mismatch");
    let n = params.n;
    let v = params.v();
    let o = params.o;
    let t = params.kernel_vecs_for_solve();

    let c_bytes = ct.c.to_bytes();
    let mut ss_rej = shake256_32(
        b"BiVine2-REJ",
        &[&[params.id], &sk.pk_hash, &sk.s_rej, &c_bytes],
    );

    if ct.c.rows != n || ct.c.cols != n || ct.c.data.len() != n * n {
        let out = SharedSecret::new(ss_rej);
        zeroize_bytes(&mut ss_rej);
        return out;
    }

    let mut sl_t = sk.s_l.transpose();
    let mut t_mat = Matrix::zeros(o, n);
    let mut acc_n = vec![0u32; n];
    for i in 0..o {
        let sl_row = sl_t.row(i);
        let c_bot_row = ct.c.row(v + i);
        for j in 0..n {
            acc_n[j] = c_bot_row[j].value() as u32;
        }
        for k_idx in 0..v {
            axpy_u32(&mut acc_n, sl_row[k_idx].value(), ct.c.row(k_idx));
        }
        let t_row = t_mat.row_mut(i);
        for j in 0..n {
            t_row[j] = Fp::from_u32(acc_n[j]);
        }
    }

    let mut sr_t = sk.s_r.transpose();
    let mut y = Matrix::zeros(o, o);
    for i in 0..o {
        let t_row = t_mat.row(i);
        let y_row = y.row_mut(i);
        for j in 0..o {
            let dot = dot_fp(&t_row[..v], sr_t.row(j));
            y_row[j] = dot + t_row[v + j];
        }
    }

    let (ns_r, has_ker_r) = y.ct_right_nullspace_fixed(t);
    let mut yt = y.transpose();
    let (ns_l, has_ker_l) = yt.ct_right_nullspace_fixed(t);

    let mut xs: Vec<Vec<Fp>> = Vec::with_capacity(t);
    for w in &ns_r {
        let mut x = vec![Fp::ZERO; n];
        for row in 0..v {
            x[row] = dot_fp(sk.s_r.row(row), w);
        }
        x[v..n].copy_from_slice(w);
        xs.push(x);
    }
    let mut ys: Vec<Vec<Fp>> = Vec::with_capacity(t);
    for z in &ns_l {
        let mut yv = vec![Fp::ZERO; n];
        for row in 0..v {
            yv[row] = dot_fp(sk.s_l.row(row), z);
        }
        yv[v..n].copy_from_slice(z);
        ys.push(yv);
    }

    let mut rhs_r = vec![Fp::ZERO; t * n];
    for (j, x) in xs.iter().enumerate() {
        for row in 0..n {
            rhs_r[j * n + row] = dot_fp(ct.c.row(row), x);
        }
    }
    let mut rhs_l = vec![Fp::ZERO; t * n];
    for (j, yv) in ys.iter().enumerate() {
        acc_n.fill(0);
        for row in 0..n {
            axpy_u32(&mut acc_n, yv[row].value(), ct.c.row(row));
        }
        for col in 0..n {
            rhs_l[j * n + col] = Fp::from_u32(acc_n[col]);
        }
    }

    // Zero-XOF linear system assembly directly from pre-expanded `esk.epk.ms`!
    let mut a_right = Matrix::zeros(t * n, params.k);
    let mut a_left = Matrix::zeros(t * n, params.k);
    for idx in 0..params.k {
        let m_i = &esk.epk.ms[idx];
        for (j, x) in xs.iter().enumerate() {
            for row in 0..n {
                a_right.set(j * n + row, idx, dot_fp(m_i.row(row), x));
            }
        }
        for (j, yv) in ys.iter().enumerate() {
            acc_n.fill(0);
            for row in 0..n {
                axpy_u32(&mut acc_n, yv[row].value(), m_i.row(row));
            }
            for col in 0..n {
                a_left.set(j * n + col, idx, Fp::from_u32(acc_n[col]));
            }
        }
    }

    let (mut r_hat1, solve_ok1) = Matrix::ct_solve_unique(&a_right, &rhs_r);
    let (mut r_hat2, solve_ok2) = Matrix::ct_solve_unique(&a_left, &rhs_l);

    // Zero-XOF FO reconstruction directly from `esk.epk.ms`!
    let mut acc1 = vec![0u32; n * n];
    let mut acc2 = vec![0u32; n * n];
    for idx in 0..params.k {
        let m_data = &esk.epk.ms[idx].data;
        axpy_u32(&mut acc1, r_hat1[idx].value(), m_data);
        axpy_u32(&mut acc2, r_hat2[idx].value(), m_data);
    }
    let mut sum1 = Matrix::from_vec(n, n, acc1.iter().map(|&x| Fp::from_u32(x)).collect());
    let mut sum2 = Matrix::from_vec(n, n, acc2.iter().map(|&x| Fp::from_u32(x)).collect());
    zeroize_u32(&mut acc1);
    zeroize_u32(&mut acc2);

    let fo_ok1 = ct_verify_candidate_with_sum(sk, ct, &r_hat1, &sum1);
    let fo_ok2 = ct_verify_candidate_with_sum(sk, ct, &r_hat2, &sum2);

    let ok1 = has_ker_r & solve_ok1 & fo_ok1;
    let ok2 = has_ker_l & solve_ok2 & fo_ok2;
    let ok1_m = core::hint::black_box(ok1);
    let mut r_sel_bytes = vec![0u8; params.k];
    for i in 0..params.k {
        r_sel_bytes[i] = Fp::ct_select(r_hat1[i], r_hat2[i], ok1_m).value();
    }
    let any_ok_mask = ok1 | ok2;

    let mut ss_ok = shake256_32(
        b"BiVine2-SS",
        &[&[params.id], &sk.pk_hash, &r_sel_bytes, &c_bytes],
    );
    let mut out_bytes = ct_select_32_mask(&ss_ok, &ss_rej, any_ok_mask);
    let out = SharedSecret::new(out_bytes);
    zeroize_bytes(&mut out_bytes);

    sl_t.zeroize();
    sr_t.zeroize();
    y.zeroize();
    yt.zeroize();
    t_mat.zeroize();
    a_right.zeroize();
    a_left.zeroize();
    sum1.zeroize();
    sum2.zeroize();
    zeroize_u32(&mut acc_n);
    zeroize_fp(&mut r_hat1);
    zeroize_fp(&mut r_hat2);
    zeroize_fp(&mut rhs_r);
    zeroize_fp(&mut rhs_l);
    for mut x in xs {
        zeroize_fp(&mut x);
    }
    for mut yv in ys {
        zeroize_fp(&mut yv);
    }
    for mut w in ns_r {
        zeroize_fp(&mut w);
    }
    for mut z in ns_l {
        zeroize_fp(&mut z);
    }
    zeroize_bytes(&mut r_sel_bytes);
    zeroize_bytes(&mut ss_ok);
    zeroize_bytes(&mut ss_rej);

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::masked::{MaskedSecretKey, decaps_masked_dfa};

    /// A `Ciphertext` whose matrix violates `data.len() == rows * cols` is only constructible
    /// inside the crate; both decapsulation paths must still reject it without panicking.
    #[test]
    fn test_malformed_shape_ciphertext_implicit_rejection() {
        let params = Params::TOY;
        let (_pk, sk) = keygen_deterministic(params, &[0x5Eu8; KEYGEN_SEED_BYTES]);
        let bad_ct = Ciphertext {
            c: Matrix {
                rows: params.n,
                cols: params.n,
                data: vec![Fp::ZERO; 5], // intentionally wrong length
            },
        };
        let ss = decaps(&sk, &bad_ct);
        let mut msk = MaskedSecretKey::from_secret_key(&sk, &[0x6Fu8; 32]);
        let ss_m = decaps_masked_dfa(&mut msk, &bad_ct, &[0x70u8; 32])
            .expect("malformed CT yields implicit rejection, not a fault");
        assert_eq!(ss_m, ss, "masked and unmasked implicit rejection must agree");
    }

    /// `rows * cols` overflow must be rejected in release builds too, not wrap around.
    #[cfg(feature = "std")]
    #[test]
    fn test_matrix_shape_overflow_rejected() {
        let big = usize::MAX / 2 + 1; // big * 2 wraps to 0
        assert!(Matrix::from_bytes(big, 2, &[]).is_none());
        assert!(std::panic::catch_unwind(|| Matrix::from_vec(big, 2, Vec::new())).is_err());
        assert!(std::panic::catch_unwind(|| Matrix::zeros(big, 2)).is_err());
    }
}
