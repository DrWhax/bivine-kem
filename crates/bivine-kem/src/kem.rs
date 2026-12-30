//! BiVine-KEM: Unstructured Post-Quantum Key Encapsulation Mechanism
//! from Bipartite Secret Subspace (Oil-and-Vinegar) and MinRank,
//! hardened to IND-CCA2 in the QROM via the Fujisaki-Okamoto transform (FO^{⊥/}).

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::field::{Fp, SharedSecret, ZeroizingBytes, zeroize_bytes, zeroize_fp};
use crate::linalg::Matrix;
use crate::params::{ENCAPS_SEED_BYTES, KEYGEN_SEED_BYTES, Params, REJ_SEED_BYTES};
#[cfg(feature = "std")]
use crate::rng::{RngError, os_random_96};
use crate::simd::{self, MulTab, axpy_tab};
use crate::decaps_core::{self, CoreFaults, PublicPasses, SkView};
use crate::domain;
use crate::xof::{Shake128x2, Shake128x4};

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
/// Fields are crate-private. A secret key is always derived from its 96-byte KeyGen seed
/// (`keygen*` or `SecretKey::from_bytes`), so `pk`, `pk_hash` and the trapdoor agree by
/// construction and no consistency check is needed when a key is loaded.
pub struct SecretKey {
    pub(crate) params: Params,
    /// KeyGen seed `pk_seed_in (32B) || sk_seed (64B)`; the serialized key is `id || seed`.
    pub(crate) seed: [u8; KEYGEN_SEED_BYTES],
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
            seed: self.seed,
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
            .field("seed", &"[REDACTED]")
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
        for b in &mut self.seed {
            unsafe { core::ptr::write_volatile(b, 0u8) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Single-matrix KEM ciphertext: `C = sum_i r_i M_i + E` in `GF(2^8)^{n x n}`
/// (`r` in `GF(2^8)^K` is the message itself).
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ciphertext {
    pub c: Matrix, // n x n
}

/// Optional pre-expanded Public Key storing all `K` unstructured matrices `M_0..M_{K-1}`
/// in RAM (`K * n * n` bytes: about 2.5 MB at level 1) to eliminate 100% of XOF expansion during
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
        let r_blocks = Fp::slice_from_bytes(&bytes[33..]).to_vec();
        Some(Self {
            params,
            pk_seed,
            r_blocks,
        })
    }

    pub fn hash(&self) -> [u8; 32] {
        let raw = self.to_bytes();
        domain::shake256_32(domain::PKHASH, self.params.id, &[&raw])
    }

    #[inline]
    pub fn r_block_slice(&self, idx: usize) -> &[Fp] {
        let sz = self.params.o * self.params.o;
        &self.r_blocks[idx * sz..(idx + 1) * sz]
    }
}

impl SecretKey {
    /// Serialize the secret key as `id || seed` (`params.sk_bytes()` = 97 bytes), wrapped in
    /// `ZeroizingBytes` so the serialized seed is scrubbed on `Drop`.
    pub fn to_bytes(&self) -> ZeroizingBytes {
        let mut out = Vec::with_capacity(self.params.sk_bytes());
        out.push(self.params.id);
        out.extend_from_slice(&self.seed);
        ZeroizingBytes::new(out)
    }

    /// Deserialize a secret key `id || seed` and re-derive the whole key from the seed
    /// (one KeyGen). Every 96-byte seed is a valid key, so only the length and `id` are checked.
    pub fn from_bytes(params: Params, bytes: &[u8]) -> Option<Self> {
        if !params.validate() || bytes.len() != params.sk_bytes() || bytes[0] != params.id {
            return None;
        }
        let mut seed = [0u8; KEYGEN_SEED_BYTES];
        seed.copy_from_slice(&bytes[1..]);
        let (_pk, sk) = keygen_deterministic(params, &seed);
        zeroize_bytes(&mut seed);
        Some(sk)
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
            for_each_block(params, &pk.pk_seed, None, start, end, |idx, lb, pb, qb| {
                let r_blk = pk.r_block_slice(idx);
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
                out.push(m);
            });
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
                        handles.push(s.spawn(move || {
                            let _dit = crate::ct::DitGuard::new();
                            f(start, end)
                        }));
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

    let mut xof = domain::shake128(domain::PUB, params.id);
    xof.update(pk_seed);
    xof.update(&(idx as u32).to_le_bytes());
    xof.squeeze_fp(l_buf);
    xof.squeeze_fp(p_buf);
    xof.squeeze_fp(q_buf);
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
    let in0 = domain::pub_input(params.id, pk_seed, idx0);
    let in1 = domain::pub_input(params.id, pk_seed, idx1);

    let mut x2 = Shake128x2::new_absorbed_short(&in0, &in1);
    x2.squeeze_fp_both(l0, l1);
    x2.squeeze_fp_both(p0, p1);
    x2.squeeze_fp_both(q0, q1);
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
    let ins = idxs.map(|idx| domain::pub_input(params.id, pk_seed, idx));
    let mut x4 = Shake128x4::new_absorbed_short([&ins[0], &ins[1], &ins[2], &ins[3]]);
    let [l0, l1, l2, l3] = l;
    x4.squeeze_fp_4([l0.as_mut_slice(), l1.as_mut_slice(), l2.as_mut_slice(), l3.as_mut_slice()]);
    let [p0, p1, p2, p3] = p;
    x4.squeeze_fp_4([p0.as_mut_slice(), p1.as_mut_slice(), p2.as_mut_slice(), p3.as_mut_slice()]);
    let [q0, q1, q2, q3] = q;
    x4.squeeze_fp_4([q0.as_mut_slice(), q1.as_mut_slice(), q2.as_mut_slice(), q3.as_mut_slice()]);
}

/// Expand `(L_idx, P_idx, Q_idx)` for `idx = order[i]` (or `idx = i` when `order` is `None`),
/// `i` in `start..end`, four lanes at a time, and call `f(i, L, P, Q)` for each in order: the
/// callback gets the position `i`, never the index. With a secret `order` (the masked path) the
/// index only selects which public matrix SHAKE expands next; no memory is read at it.
fn for_each_block(
    params: Params,
    pk_seed: &[u8; 32],
    order: Option<&[usize]>,
    start: usize,
    end: usize,
    mut f: impl FnMut(usize, &[Fp], &[Fp], &[Fp]),
) {
    let (v, o) = (params.v(), params.o);
    let mut l_b: [Vec<Fp>; 4] = core::array::from_fn(|_| vec![Fp::ZERO; v * v]);
    let mut p_b: [Vec<Fp>; 4] = core::array::from_fn(|_| vec![Fp::ZERO; v * o]);
    let mut q_b: [Vec<Fp>; 4] = core::array::from_fn(|_| vec![Fp::ZERO; o * v]);
    let at = |i: usize| order.map_or(i, |p| p[i]);
    let mut i = start;
    while i + 3 < end {
        let ks = [at(i), at(i + 1), at(i + 2), at(i + 3)];
        expand_public_blocks_x4(params, pk_seed, ks, &mut l_b, &mut p_b, &mut q_b);
        for lane in 0..4 {
            f(i + lane, &l_b[lane], &p_b[lane], &q_b[lane]);
        }
        i += 4;
    }
    while i < end {
        let k_i = at(i);
        expand_public_blocks(params, pk_seed, k_i, &mut l_b[0], &mut p_b[0], &mut q_b[0]);
        f(i, &l_b[0], &p_b[0], &q_b[0]);
        i += 1;
    }
}

/// Deterministically generate a BiVine-KEM keypair from a 96-byte master seed
/// `seed = pk_seed_in (32B) || sk_seed (64B)`.
///
/// `pk_seed` is derived solely from `seed[0..32]` via `"BiVine-PKSEED"`, completely decoupling
/// the published `pk_seed` from the 512-bit secret seed `sk_seed = seed[32..96]` (blocking
/// 1-hash Grover and multi-user preimage attacks against `pk_seed`). Secret material
/// `(s_rej, S_L, S_R)` is derived from `SHAKE256("BiVine-KEYGEN" || id || pk_seed || sk_seed)`.
pub fn keygen_deterministic(params: Params, seed: &[u8; KEYGEN_SEED_BYTES]) -> (PublicKey, SecretKey) {
    let _dit = crate::ct::DitGuard::new();
    assert!(params.validate(), "invalid BiVine-KEM parameter set");
    let v = params.v();
    let o = params.o;

    // Derive public pk_seed solely from seed[0..32], then derive secret material from
    // 512-bit sk_seed = seed[32..96] salted with pk_seed.
    let pk_seed = domain::shake256_32(domain::PKSEED, params.id, &[&seed[..32]]);
    let mut xof = domain::shake256(domain::KEYGEN, params.id);
    xof.update(&pk_seed);
    xof.update(&seed[32..]);

    let s_rej = xof.squeeze_96();

    let mut sl_data = vec![Fp::ZERO; v * o];
    let mut sr_data = vec![Fp::ZERO; v * o];
    xof.squeeze_fp(&mut sl_data);
    xof.squeeze_fp(&mut sr_data);

    let s_l = Matrix::from_vec(v, o, sl_data);
    let s_r = Matrix::from_vec(v, o, sr_data);
    let mut sl_t = s_l.transpose(); // o x v
    // Prepared multipliers of S_L^T (secret; wiped below): sl_tabs[i*v + t] = S_L[t, i].
    let mut sl_tabs = vec![MulTab::ZERO; o * v];
    simd::mul_tabs(&sl_t.data, &mut sl_tabs);
    // Prepared multipliers of S_R^T (secret; wiped below): sr_tabs[c*v + t] = S_R[t, c]. S_R is
    // the same for every form, so its tables are built once instead of one per scalar of tmp.
    let mut sr_t = s_r.transpose(); // o x v
    let mut sr_tabs = vec![MulTab::ZERO; o * v];
    simd::mul_tabs(&sr_t.data, &mut sr_tabs);

    // R_i = (S_L^T L_i + Q_i) S_R + S_L^T P_i for i = 0..K (characteristic 2: no sign), as
    // scalar-times-row updates only. 4-way SHAKE128 expansion, split across threads when the
    // `parallel` feature is on; every worker wipes its own scratch.
    let mut r_blocks = vec![Fp::ZERO; params.k * o * o];

    let process_range = |start: usize, count: usize, r_chunk: &mut [Fp]| {
        let mut tmp_ov = vec![Fp::ZERO; o * v];
        let mut tmp_vo = vec![Fp::ZERO; v * o]; // tmp^T
        let mut bt = vec![Fp::ZERO; o * o]; // (tmp S_R)^T
        for_each_block(params, &pk_seed, None, start, start + count, |idx, l_buf, p_buf, q_buf| {
            let local = idx - start;
            let r_out = &mut r_chunk[local * o * o..(local + 1) * o * o];
            // tmp = S_L^T L_i + Q_i (o x v): row i = Q_i[i, :] + sum_t S_L[t, i] L_i[t, :]
            for i in 0..o {
                let out_row = &mut tmp_ov[i * v..(i + 1) * v];
                out_row.copy_from_slice(&q_buf[i * v..(i + 1) * v]);
                for t in 0..v {
                    axpy_tab(out_row, &sl_tabs[i * v + t], &l_buf[t * v..(t + 1) * v]);
                }
            }
            // (tmp S_R)^T row c = sum_t S_R[t, c] tmp^T[t, :], with the prepared S_R tables.
            simd::transpose(&tmp_ov, o, v, v, &mut tmp_vo, o);
            for c in 0..o {
                let bt_row = &mut bt[c * o..(c + 1) * o];
                bt_row.fill(Fp::ZERO);
                for t in 0..v {
                    axpy_tab(bt_row, &sr_tabs[c * v + t], &tmp_vo[t * o..(t + 1) * o]);
                }
            }
            // R_i row i = sum_t S_L[t, i] P_i[t, :] + (tmp S_R)[i, :]
            for i in 0..o {
                let out_row = &mut r_out[i * o..(i + 1) * o];
                out_row.fill(Fp::ZERO);
                for t in 0..v {
                    axpy_tab(out_row, &sl_tabs[i * v + t], &p_buf[t * o..(t + 1) * o]);
                }
                for (c, x) in out_row.iter_mut().enumerate() {
                    *x += bt[c * o + i];
                }
            }
        });
        zeroize_fp(&mut tmp_ov);
        zeroize_fp(&mut tmp_vo);
        zeroize_fp(&mut bt);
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
                    s.spawn(move || {
                        let _dit = crate::ct::DitGuard::new();
                        pr(st, count, r_chunk)
                    });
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
    simd::zeroize_tabs(&mut sl_tabs);
    sr_t.zeroize();
    simd::zeroize_tabs(&mut sr_tabs);

    let pk = PublicKey {
        params,
        pk_seed,
        r_blocks,
    };
    let pk_hash = pk.hash();
    let sk = SecretKey {
        params,
        seed: *seed,
        s_l,
        s_r,
        s_rej,
        pk: pk.clone(),
        pk_hash,
    };
    (pk, sk)
}

/// Derive the `K`-element message vector `r` in `GF(2^8)^K` from a 96-byte (768-bit) encapsulation seed.
fn ct_derive_r_from_seed(params: Params, pk_hash: &[u8; 32], seed: &[u8; ENCAPS_SEED_BYTES]) -> Vec<Fp> {
    let mut xof = domain::shake256(domain::R, params.id);
    xof.update(pk_hash);
    xof.update(seed);
    let mut r = vec![Fp::ZERO; params.k];
    xof.squeeze_fp(&mut r);
    r
}

/// 100% fixed-schedule, branchless 1-shot noise factor derivation `(U, V)` directly from `r`:
/// `(U, V) = SHAKE256(H(E) || pk_hash || r_bytes)` (header `H` as in `domain`) (`E = U * V^T`, rank `<= r_E`).
pub(crate) fn ct_derive_e_factors(
    params: Params,
    pk_hash: &[u8; 32],
    r_bytes: &[u8],
) -> (Matrix, Matrix) {
    let mut xof = domain::shake256(domain::E, params.id);
    xof.update(pk_hash);
    xof.update(r_bytes);

    let mut u_data = vec![Fp::ZERO; params.n * params.r_e];
    xof.squeeze_fp(&mut u_data);
    let u = Matrix::from_vec(params.n, params.r_e, u_data);

    let mut v_data = vec![Fp::ZERO; params.n * params.r_e];
    xof.squeeze_fp(&mut v_data);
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
        // The barrier keeps LLVM from replacing the loop by its closed form `k / nthreads`.
        c = crate::ct::opaque(c + 4);
    }
    c
}

/// Stream-compute `sum_{i=0}^{K-1} r[i] * M_i` with 4-way SHAKE128 expansion, split across
/// threads when the `parallel` feature is on (the per-thread partial sums are XORed).
pub(crate) fn compute_linear_combination(pk: &PublicKey, r: &[Fp]) -> Matrix {
    let params = pk.params;
    let n = params.n;
    assert_eq!(r.len(), params.k);
    let accum_range = |start: usize, end: usize| -> Vec<Fp> {
        let mut acc = vec![Fp::ZERO; n * n];
        for_each_block(params, &pk.pk_seed, None, start, end, |idx, l, p, q| {
            let mut t = MulTab::new(r[idx]);
            decaps_core::accumulate_blocks_one(params, l, p, q, pk.r_block_slice(idx), &t, &mut acc);
            t.zeroize();
        });
        acc
    };
    let mut total = vec![Fp::ZERO; n * n];
    for_each_chunk(params.k, accum_range, |mut part| {
        simd::add_into(&mut total, &part);
        zeroize_fp(&mut part);
    });
    Matrix::from_vec(n, n, total)
}

/// `out1 = sum_i r1[i] M_i` and `out2 = sum_i r2[i] M_i` (`n*n` each), with 4-way SHAKE128
/// expansion split across threads. Pass 2 of `decaps`.
fn two_linear_combinations(pk: &PublicKey, r1: &[Fp], r2: &[Fp], out1: &mut [Fp], out2: &mut [Fp]) {
    let params = pk.params;
    let n = params.n;
    assert_eq!(r1.len(), params.k);
    assert_eq!(r2.len(), params.k);
    let accum_range = |start: usize, end: usize| -> (Vec<Fp>, Vec<Fp>) {
        let mut acc1 = vec![Fp::ZERO; n * n];
        let mut acc2 = vec![Fp::ZERO; n * n];
        for_each_block(params, &pk.pk_seed, None, start, end, |idx, l, p, q| {
            decaps_core::accumulate_blocks(params, l, p, q, pk.r_block_slice(idx), r1[idx], r2[idx], &mut acc1, &mut acc2);
        });
        (acc1, acc2)
    };
    out1.fill(Fp::ZERO);
    out2.fill(Fp::ZERO);
    for_each_chunk(params.k, accum_range, |(mut p1, mut p2)| {
        simd::add_into(out1, &p1);
        simd::add_into(out2, &p2);
        zeroize_fp(&mut p1);
        zeroize_fp(&mut p2);
    });
}

/// Run `work(start, end)` over `0..k`, split into 4-aligned chunks across threads when the
/// `parallel` feature is on and `k` is large enough, and feed each result to `sink` in order.
fn for_each_chunk<T: Send>(k: usize, work: impl Fn(usize, usize) -> T + Sync, mut sink: impl FnMut(T)) {
    #[cfg(feature = "parallel")]
    {
        let nthreads = effective_threads(k);
        if nthreads > 1 {
            let chunk = chunk_4aligned(k, nthreads);
            let f = &work;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(nthreads);
                let mut start = 0;
                while start < k {
                    let end = core::cmp::min(start + chunk, k);
                    handles.push(s.spawn(move || {
                            let _dit = crate::ct::DitGuard::new();
                            f(start, end)
                        }));
                    start = end;
                }
                for h in handles {
                    sink(h.join().expect("decaps worker panicked"));
                }
            });
            return;
        }
    }
    sink(work(0, k));
}

/// Public-matrix passes of `decaps`: `M_i` streamed from `pk_seed` with 4-way SHAKE128,
/// split across threads.
struct StreamingPassesX4<'a> {
    pk: &'a PublicKey,
}

impl PublicPasses for StreamingPassesX4<'_> {
    fn pass1(&self, xs: &[Fp], _ys: &[Fp], ytabs: &[MulTab], a_right: &mut [Fp], a_left: &mut [Fp], mp: usize, _work_fp: &mut [Fp]) {
        let pk = self.pk;
        let params = pk.params;
        let tn = params.kernel_vecs_for_solve() * params.n;
        let build = |start: usize, end: usize| -> (usize, usize, Vec<Fp>, Vec<Fp>) {
            let count = end - start;
            let mut cols_r = vec![Fp::ZERO; count * tn];
            let mut cols_l = vec![Fp::ZERO; count * tn];
            for_each_block(params, &pk.pk_seed, None, start, end, |idx, l, p, q| {
                let local = idx - start;
                decaps_core::columns_from_blocks(
                    params,
                    l,
                    p,
                    q,
                    pk.r_block_slice(idx),
                    xs,
                    ytabs,
                    &mut cols_r[local * tn..(local + 1) * tn],
                    &mut cols_l[local * tn..(local + 1) * tn],
                );
            });
            (start, count, cols_r, cols_l)
        };
        for_each_chunk(params.k, build, |(start, count, mut cols_r, mut cols_l)| {
            for local in 0..count {
                let col = (start + local) * mp;
                a_right[col..col + tn].copy_from_slice(&cols_r[local * tn..(local + 1) * tn]);
                a_left[col..col + tn].copy_from_slice(&cols_l[local * tn..(local + 1) * tn]);
            }
            zeroize_fp(&mut cols_r);
            zeroize_fp(&mut cols_l);
        });
    }

    fn pass2(&self, r1: &[Fp], r2: &[Fp], acc1: &mut [Fp], acc2: &mut [Fp], _work_fp: &mut [Fp]) {
        two_linear_combinations(self.pk, r1, r2, acc1, acc2);
    }
}

/// Public-matrix passes of `decaps_expanded`: `M_i` read from the expanded public key.
struct ExpandedPasses<'a> {
    epk: &'a ExpandedPublicKey,
}

impl PublicPasses for ExpandedPasses<'_> {
    fn pass1(&self, xs: &[Fp], _ys: &[Fp], ytabs: &[MulTab], a_right: &mut [Fp], a_left: &mut [Fp], mp: usize, _work_fp: &mut [Fp]) {
        let params = self.epk.params;
        let tn = params.kernel_vecs_for_solve() * params.n;
        for (idx, m_i) in self.epk.ms.iter().enumerate() {
            let col = idx * mp;
            decaps_core::columns_from_full(params, &m_i.data, xs, ytabs, &mut a_right[col..col + tn], &mut a_left[col..col + tn]);
        }
    }

    fn pass2(&self, r1: &[Fp], r2: &[Fp], acc1: &mut [Fp], acc2: &mut [Fp], _work_fp: &mut [Fp]) {
        acc1.fill(Fp::ZERO);
        acc2.fill(Fp::ZERO);
        for (idx, m_i) in self.epk.ms.iter().enumerate() {
            let (mut t1, mut t2) = (MulTab::new(r1[idx]), MulTab::new(r2[idx]));
            axpy_tab(acc1, &t1, &m_i.data);
            axpy_tab(acc2, &t2, &m_i.data);
            t1.zeroize();
            t2.zeroize();
        }
    }
}

/// Fused single-pass shuffled computation of SIX linear combinations `sum_i r_s[i] * M_i`
/// (3 XOR shares x 2 FO sides) in Fisher-Yates shuffled order `perm[0..K]` using 4-way SHAKE128
/// (`expand_public_blocks_x4`) and the `simd` kernels, keeping all 3 share accumulators strictly
/// barrier-separated for 2nd-order DPA + horizontal-template hiding (`AVA_VAN.5`).
#[allow(clippy::type_complexity)]
pub(crate) fn compute_six_linear_combinations_shuffled(
    pk: &PublicKey,
    perm: &[usize],
    r_blocks_proc: &[Fp],
    r1: [&[Fp]; 3],
    r2: [&[Fp]; 3],
) -> ([Matrix; 3], [Matrix; 3]) {
    let params = pk.params;
    let n = params.n;
    let oo = params.o * params.o;
    assert_eq!(perm.len(), params.k);
    assert_eq!(r_blocks_proc.len(), params.k * oo);
    for s in 0..3 {
        assert_eq!(r1[s].len(), params.k);
        assert_eq!(r2[s].len(), params.k);
    }

    let accum_range = |start: usize, end: usize| -> ([Vec<Fp>; 3], [Vec<Fp>; 3]) {
        let mut a1: [Vec<Fp>; 3] = core::array::from_fn(|_| vec![Fp::ZERO; n * n]);
        let mut a2: [Vec<Fp>; 3] = core::array::from_fn(|_| vec![Fp::ZERO; n * n]);
        for_each_block(params, &pk.pk_seed, Some(perm), start, end, |pos, l, p, q| {
            let r_blk = &r_blocks_proc[pos * oo..(pos + 1) * oo];
            for s in 0..3 {
                decaps_core::accumulate_blocks(params, l, p, q, r_blk, r1[s][pos], r2[s][pos], &mut a1[s], &mut a2[s]);
                crate::ct::opaque(&a1[s]);
                crate::ct::opaque(&a2[s]);
            }
        });
        (a1, a2)
    };

    let mut t1: [Vec<Fp>; 3] = core::array::from_fn(|_| vec![Fp::ZERO; n * n]);
    let mut t2: [Vec<Fp>; 3] = core::array::from_fn(|_| vec![Fp::ZERO; n * n]);
    for_each_chunk(params.k, accum_range, |(mut p1, mut p2)| {
        for s in 0..3 {
            simd::add_into(&mut t1[s], &p1[s]);
            simd::add_into(&mut t2[s], &p2[s]);
            crate::ct::opaque(&t1[s]);
            crate::ct::opaque(&t2[s]);
            zeroize_fp(&mut p1[s]);
            zeroize_fp(&mut p2[s]);
        }
    });
    let m1 = t1.map(|d| Matrix::from_vec(n, n, d));
    let m2 = t2.map(|d| Matrix::from_vec(n, n, d));
    (m1, m2)
}

/// Deterministic Encapsulation from a 96-byte (768-bit) random seed `m` (derives `r` in `GF(2^8)^K`,
/// derives `E = U*V^T` directly from `r`, outputs pure single-matrix `ct = C`).
pub fn encaps_deterministic(pk: &PublicKey, m: &[u8; ENCAPS_SEED_BYTES]) -> (Ciphertext, SharedSecret) {
    let _dit = crate::ct::DitGuard::new();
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

    let mut vt = v.transpose();
    let mut e = u.mul(&vt); // E = U * V^T (rank <= r_E), row by row
    vt.zeroize();
    let mut sum_rm = compute_linear_combination(pk, &r);
    let mut c_data = vec![Fp::ZERO; params.n * params.n];
    for i in 0..c_data.len() {
        c_data[i] = sum_rm.data[i] + e.data[i];
    }
    let c = Matrix::from_vec(params.n, params.n, c_data);
    let c_bytes = c.to_bytes();
    let ss = SharedSecret::new(domain::shake256_32(domain::SS, params.id, &[&pk_hash, &r_bytes, &c_bytes],
    ));

    zeroize_fp(&mut r);
    zeroize_bytes(&mut r_bytes);
    u.zeroize();
    v.zeroize();
    e.zeroize();
    sum_rm.zeroize();

    (Ciphertext { c }, ss)
}

/// Fault-injection test support only. Like `encaps_deterministic`, but one entry of the error
/// factor `V` is changed: `C' = sum r_i M_i + U V'^T` still decodes to the same `r`, and the FO
/// re-encryption check rejects it. Returns `C'` and `H(SS, pk_hash, r, C')`, the key that a
/// decapsulation would output only if it wrongly accepted `C'` (`scripts/binary_fi_audit.py`
/// uses it as the bypass oracle).
#[doc(hidden)]
pub fn encaps_fo_invalid_for_testing(pk: &PublicKey, m: &[u8; ENCAPS_SEED_BYTES]) -> (Ciphertext, SharedSecret) {
    let params = pk.params;
    let pk_hash = pk.hash();
    let r = ct_derive_r_from_seed(params, &pk_hash, m);
    let r_bytes: Vec<u8> = r.iter().map(|x| x.value()).collect();
    let (u, mut v) = ct_derive_e_factors(params, &pk_hash, &r_bytes);
    v.data[0] += Fp::ONE;
    let e = u.mul(&v.transpose());
    let sum_rm = compute_linear_combination(pk, &r);
    let c_data = sum_rm.data.iter().zip(&e.data).map(|(&a, &b)| a + b).collect();
    let c = Matrix::from_vec(params.n, params.n, c_data);
    let ss = SharedSecret::new(domain::shake256_32(domain::SS, params.id, &[&pk_hash, &r_bytes, &c.to_bytes()]));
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

    let mut vt = v.transpose();
    let mut e = u.mul(&vt);
    vt.zeroize();
    let mut c_data = e.data.clone();
    for idx in 0..params.k {
        let mut t = MulTab::new(r[idx]);
        axpy_tab(&mut c_data, &t, &epk.ms[idx].data);
        t.zeroize();
    }
    let c = Matrix::from_vec(n, n, c_data);
    let c_bytes = c.to_bytes();
    let ss = SharedSecret::new(domain::shake256_32(domain::SS, params.id, &[&epk.pk_hash, &r_bytes, &c_bytes],
    ));

    zeroize_fp(&mut r);
    zeroize_bytes(&mut r_bytes);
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

/// Run the shared decapsulation core (`decaps_core`) with heap scratch.
fn decaps_with<P: PublicPasses>(sk: &SecretKey, ct: &Ciphertext, passes: &P) -> SharedSecret {
    let _dit = crate::ct::DitGuard::new();
    let params = sk.params;
    let n = params.n;
    let mut c_bytes = ct.c.to_bytes();
    if ct.c.rows != n || ct.c.cols != n || ct.c.data.len() != n * n {
        let mut ss_rej = domain::shake256_32(domain::REJ, params.id, &[&sk.pk_hash, &sk.s_rej, &c_bytes]);
        let out = SharedSecret::new(ss_rej);
        zeroize_bytes(&mut ss_rej);
        return out;
    }
    let mut fp = vec![Fp::ZERO; decaps_core::core_scratch_fp_len(params)];
    let mut u8s = vec![0u8; decaps_core::core_scratch_u8_len(params)];
    let view = SkView { params, s_l: &sk.s_l.data, s_r: &sk.s_r.data, s_rej: &sk.s_rej, pk_hash: &sk.pk_hash };
    let mut res = decaps_core::decaps_core(&view, &c_bytes, passes, &mut fp, &mut u8s, CoreFaults::default(), 0);
    // On a detected fault `res.ss` already is the implicit-rejection key.
    let out = SharedSecret::new(res.ss);
    zeroize_bytes(&mut res.ss);
    zeroize_bytes(&mut c_bytes);
    out
}

/// Decapsulate `ct` (SPEC.md, Section 6.4) with the shared constant-time core
/// [`decaps_core::decaps_core`]: both kernel branches, fixed-schedule Gauss-Jordan, a redundant
/// FO re-encryption decision and implicit rejection. The public matrices are streamed from
/// `pk_seed` twice (one pass per stage) with 4-way SHAKE128, split across threads.
pub fn decaps(sk: &SecretKey, ct: &Ciphertext) -> SharedSecret {
    decaps_with(sk, ct, &StreamingPassesX4 { pk: &sk.pk })
}

/// Decapsulation with a pre-expanded key: the same core as [`decaps`], reading the public
/// matrices from memory instead of re-deriving them (bit-exact to `decaps(&esk.sk, ct)`).
pub fn decaps_expanded(esk: &ExpandedSecretKey, ct: &Ciphertext) -> SharedSecret {
    assert_eq!(esk.epk.ms.len(), esk.sk.params.k, "expanded secret key matrix count mismatch");
    decaps_with(&esk.sk, ct, &ExpandedPasses { epk: &esk.epk })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::masked::{MaskedSecretKey, decaps_masked_dfa};

    /// `K` need not be a multiple of 4 (or even): the 4-way SHAKE128 loops expand the tail one
    /// lane at a time. Every residue of `K mod 4` must round-trip, with all decapsulation paths
    /// (streaming, expanded, bare metal) agreeing, on valid and tampered ciphertexts.
    #[test]
    fn test_any_k_residue_round_trips_on_all_paths() {
        use crate::baremetal::{
            decaps_baremetal, decaps_scratch_fp_len, decaps_scratch_u8_len, expand_sk_baremetal,
            keygen_scratch_fp_len,
        };
        for k in [17usize, 18, 19, 20] {
            let params = Params { name: "toy-k", id: 0, o: 10, n: 30, k, r_e: 6 };
            assert!(params.validate());
            let (pk, sk) = keygen_deterministic(params, &[k as u8; KEYGEN_SEED_BYTES]);
            let (ct, ss) = encaps_deterministic(&pk, &[0x77u8; ENCAPS_SEED_BYTES]);
            assert_eq!(decaps(&sk, &ct), ss, "K = {k}");
            let esk = ExpandedSecretKey::from_secret_key(&sk);
            assert_eq!(decaps_expanded(&esk, &ct), ss, "K = {k} (expanded)");

            let mut sk_b = sk.to_bytes().as_slice().to_vec();
            let mut esk_b = vec![0u8; params.expanded_sk_bytes()];
            let mut kg_fp = vec![Fp::ZERO; keygen_scratch_fp_len(params)];
            let vsk = expand_sk_baremetal(params, &sk_b, &mut esk_b, &mut kg_fp).unwrap();
            let mut fp = vec![Fp::ZERO; decaps_scratch_fp_len(params)];
            let mut u8s = vec![0u8; decaps_scratch_u8_len(params)];
            let ct_b = ct.to_bytes();
            assert_eq!(decaps_baremetal(params, &esk_b, &vsk, &ct_b, &mut fp, &mut u8s).unwrap(), ss);

            let mut bad = ct.clone();
            bad.c.data[7] += Fp::ONE;
            let rej = decaps(&sk, &bad);
            assert_ne!(rej, ss);
            assert_eq!(decaps_expanded(&esk, &bad), rej);
            let bad_b = bad.to_bytes();
            assert_eq!(decaps_baremetal(params, &esk_b, &vsk, &bad_b, &mut fp, &mut u8s).unwrap(), rej);
            zeroize_bytes(&mut sk_b);
        }
    }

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

    #[test]
    fn test_fo_invalid_ciphertext_is_rejected() {
        // The FI-audit oracle: C' decodes to r but fails FO, so every decaps path must return
        // the implicit-rejection key and never H(SS, pk_hash, r, C').
        for params in [Params::TOY, Params::BIVINE_128] {
            let (pk, sk) = keygen_deterministic(params, &[0x3Cu8; KEYGEN_SEED_BYTES]);
            let (ct, ss_accept) = encaps_fo_invalid_for_testing(&pk, &[0xC3u8; ENCAPS_SEED_BYTES]);
            let ss_rej = domain::shake256_32(domain::REJ, params.id, &[&sk.pk_hash, &sk.s_rej, &ct.c.to_bytes()]);
            let ss = decaps(&sk, &ct);
            assert!(ss != ss_accept, "{}: FO-invalid ciphertext accepted", params.name);
            assert_eq!(ss.as_bytes(), &ss_rej, "{}", params.name);
            let ss_exp = decaps_expanded(&ExpandedSecretKey::from_secret_key(&sk), &ct);
            assert_eq!(ss_exp.as_bytes(), &ss_rej, "{}: expanded", params.name);
            let mut msk = MaskedSecretKey::from_secret_key(&sk, &[0x11u8; 32]);
            let ss_m = decaps_masked_dfa(&mut msk, &ct, &[0x22u8; 32]).expect("no fault");
            assert!(ss_m != ss_accept, "{}: masked accepted", params.name);
            assert_eq!(ss_m.as_bytes(), &ss_rej, "{}: masked", params.name);
        }
    }

    /// `rows * cols` overflow must be rejected in release builds too, not wrap around.
    #[cfg(feature = "std")]
    #[test]
    fn test_matrix_shape_overflow_rejected() {
        let big = usize::MAX / 2 + 1; // big * 2 wraps to 0
        assert!(Matrix::from_bytes(big, 2, &[]).is_none());
        // `catch_unwind` needs unwinding; wasm32 test builds abort on panic.
        #[cfg(panic = "unwind")]
        {
            assert!(std::panic::catch_unwind(|| Matrix::from_vec(big, 2, Vec::new())).is_err());
            assert!(std::panic::catch_unwind(|| Matrix::zeros(big, 2)).is_err());
        }
    }
}
