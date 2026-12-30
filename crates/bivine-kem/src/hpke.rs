//! HPKE (RFC 9180) in base mode with BiVine-KEM, HKDF-SHA256 and ChaCha20-Poly1305.
//!
//! # Ciphersuite
//!
//! | Component | Choice | Identifier |
//! |---|---|---|
//! | Mode | `mode_base` | `0x00` |
//! | KEM | BiVine-KEM (one per parameter set) | `0xFF00 \| params.id`, **unregistered placeholder** |
//! | KDF | HKDF-SHA256 | `0x0001` |
//! | AEAD | ChaCha20-Poly1305 | `0x0003` |
//!
//! Only `mode_base` is implemented. BiVine-KEM has no `AuthEncap`/`AuthDecap`, so `mode_auth`
//! and `mode_auth_psk` do not apply; `mode_psk` is not implemented.
//!
//! # KEM interface
//!
//! BiVine-KEM plugs into the generic KEM interface of RFC 9180, Section 4, the same way the
//! ML-KEM HPKE drafts plug in ML-KEM:
//!
//! - `Encap(pkR)` runs `KEM.Encaps(pkR)` and returns `shared_secret` = the KEM's 32-byte shared
//!   secret, used directly, and `enc` = the serialized KEM ciphertext (`n * n` bytes).
//! - `Decap(enc, skR)` runs `KEM.Decaps(skR, enc)`. Decapsulation uses implicit rejection, so it
//!   never fails: an invalid `enc` gives a pseudorandom `shared_secret`, and the AEAD then fails.
//!   The masked decapsulation can also report a detected fault (`HpkeError::Fault`).
//! - `Nsecret = 32`, `Nenc = n * n`, `Npk = pk_bytes`, `Nsk = sk_bytes` (SPEC.md, Section 2).
//!
//! The KEM's shared secret is `SHAKE256(H("BiVine3/SS") || pk_hash || r || C)` (or the
//! implicit-rejection key, which also hashes `C`), so it is bound to the public key and to `enc`.
//! The KEM uses only SHAKE, never SHA-256 or HMAC, so its hash calls cannot collide with the
//! HKDF calls of the key schedule (RFC 9180, Section 9.6).
//!
//! # KEM identifier
//!
//! RFC 9180, Section 11.1 creates the "HPKE KEM Identifiers" registry under the "Specification
//! Required" policy and defines no private-use range. BiVine-KEM is not registered. This module
//! uses `0xFF00 | params.id` (`0xFF00` toy, `0xFF01` level 1, `0xFF03` level 3, `0xFF05`
//! level 5), which the IANA registry lists as unassigned. These values are placeholders for
//! research use and may collide with a future assignment. They are not interoperable with other
//! HPKE implementations.
//!
//! # Layers
//!
//! - Key schedule, contexts, `Seal`/`Open`/`Export`: no heap, available without `alloc`.
//!   A caller that ran the KEM itself (for example with the bare-metal API) builds a context with
//!   `SenderContext::from_shared_secret` / `RecipientContext::from_shared_secret`.
//! - `SetupBaseS`/`SetupBaseR`, single-shot `SealBase`/`OpenBase` and
//!   `SendExportBase`/`ReceiveExportBase` over BiVine-KEM keys: need `alloc` (the KEM does).
//!
//! The key schedule is checked against the RFC 9180 Appendix A.2.1 test vector.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::chacha20poly1305::{ChaCha20Poly1305, KEY_LEN, NONCE_LEN, TAG_LEN};
use crate::field::{SharedSecret, zeroize_bytes};
use crate::hkdf::{self, HASH_LEN, Prk};
use crate::params::Params;

#[cfg(feature = "alloc")]
use crate::kem::{Ciphertext as KemCiphertext, PublicKey, SecretKey, decaps, encaps_deterministic};
#[cfg(feature = "std")]
use crate::masked::decaps_masked_os;
#[cfg(feature = "alloc")]
use crate::masked::{FaultError, MaskedSecretKey, decaps_masked_dfa};
#[cfg(feature = "alloc")]
use crate::params::ENCAPS_SEED_BYTES;
#[cfg(feature = "alloc")]
use crate::field::ZeroizingBytes;
#[cfg(feature = "std")]
use crate::rng::{RngError, os_random_96};

/// `mode_base`.
pub const MODE_BASE: u8 = 0x00;
/// `kdf_id` of HKDF-SHA256.
pub const KDF_ID_HKDF_SHA256: u16 = 0x0001;
/// `aead_id` of ChaCha20-Poly1305.
pub const AEAD_ID_CHACHA20_POLY1305: u16 = 0x0003;
/// High byte of the placeholder BiVine `kem_id` values (see the module documentation).
pub const KEM_ID_PLACEHOLDER_BASE: u16 = 0xFF00;

/// `Nsecret`: length of the BiVine-KEM shared secret.
pub const N_SECRET: usize = 32;
/// `Nh`: HKDF-SHA256 output length.
pub const N_H: usize = HASH_LEN;
/// `Nk`: ChaCha20-Poly1305 key length.
pub const N_K: usize = KEY_LEN;
/// `Nn`: ChaCha20-Poly1305 nonce length.
pub const N_N: usize = NONCE_LEN;
/// `Nt`: ChaCha20-Poly1305 tag length.
pub const N_T: usize = TAG_LEN;
/// Largest `L` accepted by `Export`: `255 * Nh` bytes.
pub const MAX_EXPORT_LEN: usize = 255 * N_H;

const HPKE_V1: &[u8] = b"HPKE-v1";

/// The unregistered placeholder `kem_id` for a BiVine-KEM parameter set: `0xFF00 | params.id`.
#[must_use]
pub const fn kem_id(params: &Params) -> u16 {
    KEM_ID_PLACEHOLDER_BASE | params.id as u16
}

/// `suite_id = "HPKE" || I2OSP(kem_id, 2) || I2OSP(kdf_id, 2) || I2OSP(aead_id, 2)`.
#[must_use]
pub const fn suite_id(kem_id: u16) -> [u8; 10] {
    let k = kem_id.to_be_bytes();
    let f = KDF_ID_HKDF_SHA256.to_be_bytes();
    let a = AEAD_ID_CHACHA20_POLY1305.to_be_bytes();
    [b'H', b'P', b'K', b'E', k[0], k[1], f[0], f[1], a[0], a[1]]
}

/// HPKE failure.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HpkeError {
    /// `OpenError`: the AEAD tag did not verify (wrong key, `enc`, `info`, `aad` or ciphertext).
    OpenError,
    /// `MessageLimitReachedError`: the context's sequence number is exhausted.
    MessageLimitReached,
    /// The plaintext is longer than ChaCha20-Poly1305 allows (`(2^32 - 1) * 64` bytes).
    MessageTooLong,
    /// `Export` was asked for more than `255 * Nh` bytes.
    ExportTooLong,
    /// The masked decapsulation detected a fault.
    #[cfg(feature = "alloc")]
    Fault(FaultError),
    /// The OS random number generator failed.
    #[cfg(feature = "std")]
    Rng(RngError),
}

impl core::fmt::Display for HpkeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OpenError => f.write_str("HPKE open failed"),
            Self::MessageLimitReached => f.write_str("HPKE message limit reached"),
            Self::MessageTooLong => f.write_str("HPKE plaintext too long for ChaCha20-Poly1305"),
            Self::ExportTooLong => f.write_str("HPKE export length exceeds 255 * Nh"),
            #[cfg(feature = "alloc")]
            Self::Fault(e) => write!(f, "HPKE masked decapsulation fault: {e:?}"),
            #[cfg(feature = "std")]
            Self::Rng(e) => write!(f, "HPKE: {e}"),
        }
    }
}

impl core::error::Error for HpkeError {}

#[cfg(feature = "alloc")]
impl From<FaultError> for HpkeError {
    fn from(e: FaultError) -> Self {
        Self::Fault(e)
    }
}

#[cfg(feature = "std")]
impl From<RngError> for HpkeError {
    fn from(e: RngError) -> Self {
        Self::Rng(e)
    }
}

/// `LabeledExtract(salt, label, ikm) = Extract(salt, "HPKE-v1" || suite_id || label || ikm)`.
fn labeled_extract(suite: &[u8; 10], salt: &[u8], label: &[u8], ikm: &[u8]) -> Prk {
    hkdf::extract_multi(salt, &[HPKE_V1, suite, label, ikm])
}

/// `LabeledExpand(prk, label, info, L) = Expand(prk, I2OSP(L, 2) || "HPKE-v1" || suite_id || label || info, L)`
/// with `L = out.len()`.
fn labeled_expand(
    suite: &[u8; 10],
    prk: &Prk,
    label: &[u8],
    info: &[u8],
    out: &mut [u8],
) -> Result<(), HpkeError> {
    if out.len() > MAX_EXPORT_LEN {
        return Err(HpkeError::ExportTooLong);
    }
    let l = (out.len() as u16).to_be_bytes();
    prk.expand_multi(&[&l, HPKE_V1, suite, label, info], out)
        .map_err(|_| HpkeError::ExportTooLong)
}

/// `key_schedule_context = mode || LabeledExtract("", "psk_id_hash", psk_id) ||
/// LabeledExtract("", "info_hash", info)` for `mode_base` and the default (empty) `psk_id`.
fn key_schedule_context(suite: &[u8; 10], info: &[u8]) -> [u8; 1 + 2 * N_H] {
    let psk_id_hash = labeled_extract(suite, b"", b"psk_id_hash", b"");
    let info_hash = labeled_extract(suite, b"", b"info_hash", info);
    let mut ctx = [0u8; 1 + 2 * N_H];
    ctx[0] = MODE_BASE;
    ctx[1..1 + N_H].copy_from_slice(psk_id_hash.as_bytes());
    ctx[1 + N_H..].copy_from_slice(info_hash.as_bytes());
    ctx
}

/// Role-independent part of an HPKE context. Secrets are wiped on drop.
struct Context {
    suite: [u8; 10],
    key: [u8; N_K],
    base_nonce: [u8; N_N],
    exporter_secret: Prk,
    seq: u64,
}

impl Drop for Context {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.key);
        zeroize_bytes(&mut self.base_nonce);
        self.seq = 0;
    }
}

/// `KeySchedule<ROLE>(mode_base, shared_secret, info, "", "")` for an arbitrary `kem_id`.
///
/// Private: public callers go through `SenderContext::from_shared_secret` and friends, which
/// fix `kem_id` from the BiVine parameter set. The unit tests call it directly to check the
/// RFC 9180 Appendix A vector, whose KEM is DHKEM(X25519) (`kem_id` 0x0020).
fn key_schedule(kem_id: u16, shared_secret: &[u8], info: &[u8]) -> Context {
    let suite = suite_id(kem_id);
    let ks_ctx = key_schedule_context(&suite, info);
    // secret = LabeledExtract(shared_secret, "secret", psk) with the default (empty) psk.
    let secret = labeled_extract(&suite, shared_secret, b"secret", b"");

    let mut key = [0u8; N_K];
    let mut base_nonce = [0u8; N_N];
    let mut exp = [0u8; N_H];
    // These lengths are far below 255 * Nh, so the expansions cannot fail.
    labeled_expand(&suite, &secret, b"key", &ks_ctx, &mut key).expect("Nk <= 255 * Nh");
    labeled_expand(&suite, &secret, b"base_nonce", &ks_ctx, &mut base_nonce)
        .expect("Nn <= 255 * Nh");
    labeled_expand(&suite, &secret, b"exp", &ks_ctx, &mut exp).expect("Nh <= 255 * Nh");
    let exporter_secret = Prk::from_bytes(exp);
    zeroize_bytes(&mut exp);

    Context {
        suite,
        key,
        base_nonce,
        exporter_secret,
        seq: 0,
    }
}

impl Context {
    /// `ComputeNonce(seq) = base_nonce XOR I2OSP(seq, Nn)`. The sequence number is a `u64`,
    /// left-padded with zeros to `Nn` bytes (allowed by RFC 9180, Section 5.2).
    fn compute_nonce(&self) -> [u8; N_N] {
        let mut nonce = self.base_nonce;
        let seq = self.seq.to_be_bytes();
        for (n, s) in nonce[N_N - 8..].iter_mut().zip(seq.iter()) {
            *n ^= s;
        }
        nonce
    }

    /// `IncrementSeq` would fail after this message: refuse it up front, so that no ciphertext
    /// is produced or accepted under the last nonce.
    fn check_seq(&self) -> Result<(), HpkeError> {
        if self.seq == u64::MAX {
            Err(HpkeError::MessageLimitReached)
        } else {
            Ok(())
        }
    }

    fn export(&self, exporter_context: &[u8], out: &mut [u8]) -> Result<(), HpkeError> {
        labeled_expand(
            &self.suite,
            &self.exporter_secret,
            b"sec",
            exporter_context,
            out,
        )
    }
}

/// Sender context (`Context<S>`): `Seal` and `Export`. It cannot decrypt.
pub struct SenderContext(Context);

/// Recipient context (`Context<R>`): `Open` and `Export`. It cannot encrypt.
pub struct RecipientContext(Context);

impl core::fmt::Debug for SenderContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SenderContext")
            .field("seq", &self.0.seq)
            .finish_non_exhaustive()
    }
}

impl core::fmt::Debug for RecipientContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RecipientContext")
            .field("seq", &self.0.seq)
            .finish_non_exhaustive()
    }
}

impl SenderContext {
    /// `KeyScheduleS(mode_base, shared_secret, info, "", "")` with the BiVine `kem_id` of
    /// `params`.
    ///
    /// For callers that ran `Encap` themselves (for example with the bare-metal KEM API).
    /// `shared_secret` MUST come from a BiVine-KEM encapsulation under `params`, and its
    /// ciphertext is the `enc` to send.
    pub fn from_shared_secret(params: Params, shared_secret: &SharedSecret, info: &[u8]) -> Self {
        Self(key_schedule(
            kem_id(&params),
            shared_secret.as_bytes(),
            info,
        ))
    }

    /// The sequence number of the next `Seal`.
    #[must_use]
    pub fn seq(&self) -> u64 {
        self.0.seq
    }

    /// `ContextS.Seal(aad, pt)`, in place: encrypts `buffer` and returns the 16-byte tag. The
    /// RFC's `ct` is `buffer || tag`. On error `buffer` is unchanged and `seq` does not advance.
    pub fn seal_in_place_detached(
        &mut self,
        aad: &[u8],
        buffer: &mut [u8],
    ) -> Result<[u8; N_T], HpkeError> {
        let _dit = crate::ct::DitGuard::new();
        self.0.check_seq()?;
        let nonce = self.0.compute_nonce();
        let aead = ChaCha20Poly1305::new(&self.0.key);
        let tag = aead
            .encrypt_in_place_detached(&nonce, aad, buffer)
            .map_err(|_| HpkeError::MessageTooLong)?;
        self.0.seq += 1;
        Ok(tag)
    }

    /// `ContextS.Seal(aad, pt)`: returns `ct = ciphertext || tag` (`pt.len() + 16` bytes).
    #[cfg(feature = "alloc")]
    pub fn seal(&mut self, aad: &[u8], pt: &[u8]) -> Result<Vec<u8>, HpkeError> {
        let mut out = Vec::with_capacity(pt.len() + N_T);
        out.extend_from_slice(pt);
        let tag = self.seal_in_place_detached(aad, &mut out)?;
        out.extend_from_slice(&tag);
        Ok(out)
    }

    /// `Context.Export(exporter_context, L)` with `L = out.len()` (at most `255 * Nh`).
    pub fn export(&self, exporter_context: &[u8], out: &mut [u8]) -> Result<(), HpkeError> {
        self.0.export(exporter_context, out)
    }
}

impl RecipientContext {
    /// `KeyScheduleR(mode_base, shared_secret, info, "", "")` with the BiVine `kem_id` of
    /// `params`.
    ///
    /// For callers that ran `Decap` themselves (for example with the bare-metal KEM API).
    /// `shared_secret` MUST be the output of BiVine-KEM decapsulation of `enc` under `params`.
    pub fn from_shared_secret(params: Params, shared_secret: &SharedSecret, info: &[u8]) -> Self {
        Self(key_schedule(
            kem_id(&params),
            shared_secret.as_bytes(),
            info,
        ))
    }

    /// The sequence number of the next `Open`.
    #[must_use]
    pub fn seq(&self) -> u64 {
        self.0.seq
    }

    /// `ContextR.Open(aad, ct)`, in place, with `ct = buffer || tag`. The tag is checked in
    /// constant time before anything is decrypted. On error `buffer` still holds the ciphertext
    /// and `seq` does not advance.
    pub fn open_in_place_detached(
        &mut self,
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8; N_T],
    ) -> Result<(), HpkeError> {
        let _dit = crate::ct::DitGuard::new();
        self.0.check_seq()?;
        let nonce = self.0.compute_nonce();
        let aead = ChaCha20Poly1305::new(&self.0.key);
        aead.decrypt_in_place_detached(&nonce, aad, buffer, tag)
            .map_err(|_| HpkeError::OpenError)?;
        self.0.seq += 1;
        Ok(())
    }

    /// `ContextR.Open(aad, ct)` with `ct = ciphertext || tag`. The plaintext is wiped on drop.
    #[cfg(feature = "alloc")]
    pub fn open(&mut self, aad: &[u8], ct: &[u8]) -> Result<ZeroizingBytes, HpkeError> {
        if ct.len() < N_T {
            return Err(HpkeError::OpenError);
        }
        let (body, tag) = ct.split_at(ct.len() - N_T);
        let tag: &[u8; N_T] = tag.try_into().expect("16-byte tag");
        let mut out = body.to_vec();
        // On error `out` still holds the ciphertext, which is not secret.
        self.open_in_place_detached(aad, &mut out, tag)?;
        Ok(ZeroizingBytes::new(out))
    }

    /// `Context.Export(exporter_context, L)` with `L = out.len()` (at most `255 * Nh`).
    pub fn export(&self, exporter_context: &[u8], out: &mut [u8]) -> Result<(), HpkeError> {
        self.0.export(exporter_context, out)
    }
}

// ---------------------------------------------------------------------------------------------
// SetupBase and the single-shot API over BiVine-KEM keys.
// ---------------------------------------------------------------------------------------------

/// `SetupBaseS(pkR, info)` with a caller-supplied 96-byte encapsulation seed `m`.
///
/// Returns `enc` (the KEM ciphertext; `enc.to_bytes()` is its wire form) and the sender
/// context. `m` MUST be fresh, uniformly random and secret, and MUST NOT be reused
/// (RFC 9180, Section 9.2.3): the same `(pk, m)` gives the same `enc` and keys.
#[cfg(feature = "alloc")]
pub fn setup_base_s_deterministic(
    pk: &PublicKey,
    info: &[u8],
    m: &[u8; ENCAPS_SEED_BYTES],
) -> (KemCiphertext, SenderContext) {
    let (enc, shared_secret) = encaps_deterministic(pk, m);
    let ctx = SenderContext::from_shared_secret(pk.params, &shared_secret, info);
    (enc, ctx)
}

/// `SetupBaseS(pkR, info)` with an encapsulation seed from the OS CSPRNG.
#[cfg(feature = "std")]
pub fn setup_base_s(
    pk: &PublicKey,
    info: &[u8],
) -> Result<(KemCiphertext, SenderContext), HpkeError> {
    let mut m = os_random_96()?;
    let out = setup_base_s_deterministic(pk, info, &m);
    zeroize_bytes(&mut m);
    Ok(out)
}

/// `SetupBaseR(enc, skR, info)` with the unmasked constant-time decapsulation.
#[cfg(feature = "alloc")]
pub fn setup_base_r(enc: &KemCiphertext, sk: &SecretKey, info: &[u8]) -> RecipientContext {
    let shared_secret = decaps(sk, enc);
    RecipientContext::from_shared_secret(sk.params, &shared_secret, info)
}

/// `SetupBaseR(enc, skR, info)` with the masked, fault-checked decapsulation
/// (`decaps_masked_dfa`). `fresh_entropy` MUST be fresh randomness for every call.
#[cfg(feature = "alloc")]
pub fn setup_base_r_masked_dfa(
    enc: &KemCiphertext,
    msk: &mut MaskedSecretKey,
    info: &[u8],
    fresh_entropy: &[u8; 32],
) -> Result<RecipientContext, HpkeError> {
    let shared_secret = decaps_masked_dfa(msk, enc, fresh_entropy)?;
    Ok(RecipientContext::from_shared_secret(
        msk.params(),
        &shared_secret,
        info,
    ))
}

/// `SetupBaseR(enc, skR, info)` with the masked decapsulation and OS CSPRNG entropy.
#[cfg(feature = "std")]
pub fn setup_base_r_masked(
    enc: &KemCiphertext,
    msk: &mut MaskedSecretKey,
    info: &[u8],
) -> Result<RecipientContext, HpkeError> {
    let shared_secret = decaps_masked_os(msk, enc)?;
    Ok(RecipientContext::from_shared_secret(
        msk.params(),
        &shared_secret,
        info,
    ))
}

/// Single-shot `SealBase(pkR, info, aad, pt)` with a caller-supplied encapsulation seed
/// (same rules for `m` as `setup_base_s_deterministic`). Returns `(enc, ct)`.
#[cfg(feature = "alloc")]
pub fn seal_base_deterministic(
    pk: &PublicKey,
    info: &[u8],
    aad: &[u8],
    pt: &[u8],
    m: &[u8; ENCAPS_SEED_BYTES],
) -> Result<(KemCiphertext, Vec<u8>), HpkeError> {
    let _dit = crate::ct::DitGuard::new();
    let (enc, mut ctx) = setup_base_s_deterministic(pk, info, m);
    let ct = ctx.seal(aad, pt)?;
    Ok((enc, ct))
}

/// Single-shot `SealBase(pkR, info, aad, pt)` with OS CSPRNG randomness. Returns `(enc, ct)`.
#[cfg(feature = "std")]
pub fn seal_base(
    pk: &PublicKey,
    info: &[u8],
    aad: &[u8],
    pt: &[u8],
) -> Result<(KemCiphertext, Vec<u8>), HpkeError> {
    let (enc, mut ctx) = setup_base_s(pk, info)?;
    let ct = ctx.seal(aad, pt)?;
    Ok((enc, ct))
}

/// Single-shot `OpenBase(enc, skR, info, aad, ct)`.
#[cfg(feature = "alloc")]
pub fn open_base(
    enc: &KemCiphertext,
    sk: &SecretKey,
    info: &[u8],
    aad: &[u8],
    ct: &[u8],
) -> Result<ZeroizingBytes, HpkeError> {
    let _dit = crate::ct::DitGuard::new();
    setup_base_r(enc, sk, info).open(aad, ct)
}

/// Single-shot `OpenBase` with the masked decapsulation (`decaps_masked_dfa`).
#[cfg(feature = "alloc")]
pub fn open_base_masked_dfa(
    enc: &KemCiphertext,
    msk: &mut MaskedSecretKey,
    info: &[u8],
    aad: &[u8],
    ct: &[u8],
    fresh_entropy: &[u8; 32],
) -> Result<ZeroizingBytes, HpkeError> {
    let _dit = crate::ct::DitGuard::new();
    setup_base_r_masked_dfa(enc, msk, info, fresh_entropy)?.open(aad, ct)
}

/// Single-shot `SendExportBase(pkR, info, exporter_context, L)` with a caller-supplied
/// encapsulation seed, `L = out.len()`. Returns `enc`.
#[cfg(feature = "alloc")]
pub fn send_export_deterministic(
    pk: &PublicKey,
    info: &[u8],
    exporter_context: &[u8],
    out: &mut [u8],
    m: &[u8; ENCAPS_SEED_BYTES],
) -> Result<KemCiphertext, HpkeError> {
    let (enc, ctx) = setup_base_s_deterministic(pk, info, m);
    ctx.export(exporter_context, out)?;
    Ok(enc)
}

/// Single-shot `SendExportBase(pkR, info, exporter_context, L)` with OS CSPRNG randomness,
/// `L = out.len()`. Returns `enc`.
#[cfg(feature = "std")]
pub fn send_export(
    pk: &PublicKey,
    info: &[u8],
    exporter_context: &[u8],
    out: &mut [u8],
) -> Result<KemCiphertext, HpkeError> {
    let (enc, ctx) = setup_base_s(pk, info)?;
    ctx.export(exporter_context, out)?;
    Ok(enc)
}

/// Single-shot `ReceiveExportBase(enc, skR, info, exporter_context, L)`, `L = out.len()`.
#[cfg(feature = "alloc")]
pub fn receive_export(
    enc: &KemCiphertext,
    sk: &SecretKey,
    info: &[u8],
    exporter_context: &[u8],
    out: &mut [u8],
) -> Result<(), HpkeError> {
    setup_base_r(enc, sk, info).export(exporter_context, out)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    /// Decode hex that may contain whitespace (the RFC wraps long values across lines).
    fn hex_vec(s: &str) -> std::vec::Vec<u8> {
        let digits: std::vec::Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
        assert_eq!(digits.len() % 2, 0, "odd hex length");
        digits
            .chunks(2)
            .map(|p| u8::from_str_radix(core::str::from_utf8(p).unwrap(), 16).unwrap())
            .collect()
    }

    fn hex<const N: usize>(s: &str) -> [u8; N] {
        hex_vec(s).try_into().expect("hex length")
    }

    #[test]
    fn suite_id_layout() {
        assert_eq!(&suite_id(0x0020), b"HPKE\x00\x20\x00\x01\x00\x03");
        assert_eq!(kem_id(&Params::TOY), 0xFF00);
        assert_eq!(kem_id(&Params::BIVINE_128), 0xFF01);
        assert_eq!(kem_id(&Params::BIVINE_192), 0xFF03);
        assert_eq!(kem_id(&Params::BIVINE_256), 0xFF05);
    }

    /// RFC 9180, Appendix A.2.1: DHKEM(X25519, HKDF-SHA256), HKDF-SHA256, ChaCha20Poly1305,
    /// mode_base. X25519 is not implemented here, so the vector's `shared_secret` is fed to the
    /// key schedule directly with the vector's `kem_id` (0x0020).
    /// All values below are copied from the RFC text.
    #[test]
    fn rfc9180_a21_base_x25519_hkdf_sha256_chacha20poly1305() {
        let kem_id_x25519: u16 = 32;
        let info = hex_vec("4f6465206f6e2061204772656369616e2055726e");
        let shared_secret: [u8; 32] =
            hex("0bbe78490412b4bbea4812666f7916932b828bba79942424abb65244930d69a7");
        let expected_ks_ctx: [u8; 65] = hex("00431df6cd95e11ff49d7013563baf7f11588c75a6611e
             e2a4404a49306ae4cfc5b69c5718a60cc5876c358d3f7fc31ddb598503f67be58ea1
             e798c0bb19eb9796");
        let expected_secret: [u8; 32] =
            hex("5b9cd775e64b437a2335cf499361b2e0d5e444d5cb41a8a53336d8fe402282c6");
        let expected_key: [u8; 32] =
            hex("ad2744de8e17f4ebba575b3f5f5a8fa1f69c2a07f6e7500bc60ca6e3e3ec1c91");
        let expected_base_nonce: [u8; 12] = hex("5c4d98150661b848853b547f");
        let expected_exporter_secret: [u8; 32] =
            hex("a3b010d4994890e2c6968a36f64470d3c824c8f5029942feb11e7a74b2921922");

        let suite = suite_id(kem_id_x25519);
        assert_eq!(key_schedule_context(&suite, &info), expected_ks_ctx);
        let secret = labeled_extract(&suite, &shared_secret, b"secret", b"");
        assert_eq!(secret.as_bytes(), &expected_secret);

        let ctx = key_schedule(kem_id_x25519, &shared_secret, &info);
        assert_eq!(ctx.key, expected_key);
        assert_eq!(ctx.base_nonce, expected_base_nonce);
        assert_eq!(ctx.exporter_secret.as_bytes(), &expected_exporter_secret);

        // A.2.1.1 Encryptions: (seq, aad, nonce, ct); pt is the same for all.
        let pt = hex_vec("4265617574792069732074727574682c20747275746820626561757479");
        let vectors: [(u64, &str, &str, &str); 6] = [
            (
                0,
                "436f756e742d30",
                "5c4d98150661b848853b547f",
                "1c5250d8034ec2b784ba2cfd69dbdb8af406cfe3ff938e131f0def8c8b60b4db
                 21993c62ce81883d2dd1b51a28",
            ),
            (
                1,
                "436f756e742d31",
                "5c4d98150661b848853b547e",
                "6b53c051e4199c518de79594e1c4ab18b96f081549d45ce015be002090bb119e
                 85285337cc95ba5f59992dc98c",
            ),
            (
                2,
                "436f756e742d32",
                "5c4d98150661b848853b547d",
                "71146bd6795ccc9c49ce25dda112a48f202ad220559502cef1f34271e0cb4b02
                 b4f10ecac6f48c32f878fae86b",
            ),
            (
                4,
                "436f756e742d34",
                "5c4d98150661b848853b547b",
                "63357a2aa291f5a4e5f27db6baa2af8cf77427c7c1a909e0b37214dd47db122b
                 b153495ff0b02e9e54a50dbe16",
            ),
            (
                255,
                "436f756e742d323535",
                "5c4d98150661b848853b5480",
                "18ab939d63ddec9f6ac2b60d61d36a7375d2070c9b683861110757062c52b888
                 0a5f6b3936da9cd6c23ef2a95c",
            ),
            (
                256,
                "436f756e742d323536",
                "5c4d98150661b848853b557f",
                "7a4a13e9ef23978e2c520fd4d2e757514ae160cd0cd05e556ef692370ca53076
                 214c0c40d4c728d6ed9e727a5b",
            ),
        ];

        let mut sender = SenderContext(key_schedule(kem_id_x25519, &shared_secret, &info));
        let mut recipient = RecipientContext(key_schedule(kem_id_x25519, &shared_secret, &info));
        let mut checked = 0;
        for seq in 0..=256u64 {
            // The vectors use aad = "Count-<seq>"; the same rule fills in the unlisted sequence
            // numbers, which only serve to advance the contexts.
            let aad = std::format!("Count-{seq}").into_bytes();
            assert_eq!(sender.seq(), seq);
            if let Some((_, v_aad, v_nonce, v_ct)) = vectors.iter().find(|v| v.0 == seq) {
                assert_eq!(aad, hex_vec(v_aad));
                assert_eq!(sender.0.compute_nonce().to_vec(), hex_vec(v_nonce));
                let ct = sender.seal(&aad, &pt).expect("seal");
                assert_eq!(ct, hex_vec(v_ct), "seq {seq}");
                assert_eq!(recipient.open(&aad, &ct).expect("open").as_slice(), &pt[..]);
                checked += 1;
            } else {
                let ct = sender.seal(&aad, &pt).expect("seal");
                assert_eq!(recipient.open(&aad, &ct).expect("open").as_slice(), &pt[..]);
            }
        }
        assert_eq!(checked, vectors.len());

        // A.2.1.2 Exported values (L = 32).
        let exports: [(&str, &str); 3] = [
            (
                "",
                "4bbd6243b8bb54cec311fac9df81841b6fd61f56538a775e7c80a9f40160606e",
            ),
            (
                "00",
                "8c1df14732580e5501b00f82b10a1647b40713191b7c1240ac80e2b68808ba69",
            ),
            (
                "54657374436f6e74657874",
                "5acb09211139c43b3090489a9da433e8a30ee7188ba8b0a9a1ccf0c229283e53",
            ),
        ];
        for (exporter_context, expected) in exports {
            let mut out = [0u8; 32];
            sender
                .export(&hex_vec(exporter_context), &mut out)
                .expect("export");
            assert_eq!(out.to_vec(), hex_vec(expected));
            let mut out_r = [0u8; 32];
            recipient
                .export(&hex_vec(exporter_context), &mut out_r)
                .expect("export");
            assert_eq!(out_r, out);
        }
    }

    #[test]
    fn sequence_number_limit_and_open_failure_do_not_advance() {
        let ss = [7u8; 32];
        let mut sender = SenderContext(key_schedule(0xFF00, &ss, b""));
        let mut recipient = RecipientContext(key_schedule(0xFF00, &ss, b""));
        let mut buf = *b"hello";
        let tag = sender.seal_in_place_detached(b"a", &mut buf).unwrap();

        // A bad tag leaves the ciphertext and the sequence number alone.
        let mut bad_tag = tag;
        bad_tag[0] ^= 1;
        let before = buf;
        assert_eq!(
            recipient.open_in_place_detached(b"a", &mut buf, &bad_tag),
            Err(HpkeError::OpenError)
        );
        assert_eq!(buf, before);
        assert_eq!(recipient.seq(), 0);
        recipient
            .open_in_place_detached(b"a", &mut buf, &tag)
            .unwrap();
        assert_eq!(&buf, b"hello");
        assert_eq!(recipient.seq(), 1);

        // At the last sequence number both roles refuse.
        sender.0.seq = u64::MAX;
        recipient.0.seq = u64::MAX;
        let mut msg = *b"x";
        assert_eq!(
            sender.seal_in_place_detached(b"", &mut msg),
            Err(HpkeError::MessageLimitReached)
        );
        assert_eq!(&msg, b"x");
        assert_eq!(
            recipient.open_in_place_detached(b"", &mut msg, &[0u8; 16]),
            Err(HpkeError::MessageLimitReached)
        );

        // u64::MAX - 1 is still usable, and ComputeNonce XORs the big-endian sequence number
        // into the low 8 bytes of base_nonce.
        sender.0.seq = u64::MAX - 1;
        let mut expected = sender.0.base_nonce;
        for b in expected[4..].iter_mut() {
            *b ^= 0xFF;
        }
        expected[11] ^= 0x01;
        assert_eq!(sender.0.compute_nonce(), expected);
        sender.seal_in_place_detached(b"", &mut msg).unwrap();
        assert_eq!(sender.seq(), u64::MAX);
    }

    #[test]
    fn export_length_limit() {
        let ctx = SenderContext(key_schedule(0xFF01, &[1u8; 32], b"info"));
        let mut ok = [0u8; MAX_EXPORT_LEN];
        ctx.export(b"ctx", &mut ok).unwrap();
        let mut too_long = [0u8; MAX_EXPORT_LEN + 1];
        assert_eq!(
            ctx.export(b"ctx", &mut too_long),
            Err(HpkeError::ExportTooLong)
        );
        // Different L gives unrelated output (L is part of the labeled info).
        let mut a = [0u8; 32];
        let mut b = [0u8; 33];
        ctx.export(b"ctx", &mut a).unwrap();
        ctx.export(b"ctx", &mut b).unwrap();
        assert_ne!(&a[..], &b[..32]);
    }
}
