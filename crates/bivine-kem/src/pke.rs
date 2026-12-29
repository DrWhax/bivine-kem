//! BiVine-PKE: IND-CCA2 post-quantum public-key encryption of arbitrary-length messages, as
//! single-shot HPKE (RFC 9180) in base mode over BiVine-KEM, HKDF-SHA256 and ChaCha20-Poly1305.
//!
//! The functions here are `SealBase` / `OpenBase` with `info` = empty and the caller's `aad`.
//! For a non-empty `info`, multi-message contexts or the export interface, use `crate::hpke`
//! directly; its `(enc, ct)` output has the same wire format as `PkeCiphertext`.
//!
//! # Wire format
//!
//! ```text
//! enc (n*n B, the KEM ciphertext) || body (len(plaintext) B) || tag (16B)
//! ```
//!
//! `body || tag` is the ChaCha20-Poly1305 output, i.e. the RFC 9180 `ct`. The total length is
//! `n * n + len(plaintext) + 16`.
//!
//! The `kem_id` in the HPKE `suite_id` is an unregistered placeholder (`0xFF00 | params.id`);
//! see `crate::hpke`.

use alloc::vec::Vec;

use crate::field::ZeroizingBytes;
#[cfg(feature = "std")]
use crate::field::zeroize_bytes;
use crate::hpke::{self, N_T, RecipientContext};
use crate::kem::{Ciphertext as KemCiphertext, PublicKey, SecretKey};
#[cfg(feature = "std")]
use crate::masked::decaps_masked_os;
use crate::masked::{FaultError, MaskedSecretKey, decaps_masked_dfa};
use crate::params::{ENCAPS_SEED_BYTES, Params};
#[cfg(feature = "std")]
use crate::rng::{RngError, os_random_96};

/// Length of the ChaCha20-Poly1305 tag at the end of a `PkeCiphertext`.
pub const TAG_BYTES: usize = N_T;

/// The HPKE `info` used by this module: empty.
const INFO: &[u8] = b"";

/// BiVine-PKE ciphertext: the HPKE `enc` (a BiVine-KEM ciphertext) and the AEAD output
/// `body || tag`.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PkeCiphertext {
    /// HPKE `enc`: the BiVine-KEM ciphertext.
    pub kem_ct: KemCiphertext,
    /// ChaCha20 ciphertext, as long as the plaintext.
    pub body: Vec<u8>,
    /// Poly1305 tag.
    pub tag: [u8; TAG_BYTES],
}

impl PkeCiphertext {
    /// Serialize as `kem_ct_bytes || body || tag(16B)`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let kem_b = self.kem_ct.to_bytes();
        let mut out = Vec::with_capacity(kem_b.len() + self.body.len() + TAG_BYTES);
        out.extend_from_slice(&kem_b);
        out.extend_from_slice(&self.body);
        out.extend_from_slice(&self.tag);
        out
    }

    /// Parse a ciphertext for parameter set `params`. Fails if `params` is invalid, if the input
    /// is shorter than `n * n + 16` bytes, or if the KEM ciphertext has a non-canonical byte.
    pub fn from_bytes(params: Params, bytes: &[u8]) -> Option<Self> {
        if !params.validate() {
            return None;
        }
        let kem_len = params.ct_bytes();
        if bytes.len() < kem_len.checked_add(TAG_BYTES)? {
            return None;
        }
        let kem_ct = KemCiphertext::from_bytes(params, &bytes[..kem_len])?;
        let tag_start = bytes.len() - TAG_BYTES;
        let body = bytes[kem_len..tag_start].to_vec();
        let mut tag = [0u8; TAG_BYTES];
        tag.copy_from_slice(&bytes[tag_start..]);
        Some(Self { kem_ct, body, tag })
    }

    /// The RFC 9180 `ct` (`body || tag`), as produced by `hpke::seal_base`.
    pub fn hpke_ct(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.body.len() + TAG_BYTES);
        out.extend_from_slice(&self.body);
        out.extend_from_slice(&self.tag);
        out
    }
}

/// Encrypt `plaintext` with associated data `aad`, using the 96-byte encapsulation seed `m`.
///
/// `m` MUST be fresh, uniformly random and secret for every message; reusing it repeats the
/// KEM ciphertext and the AEAD key and nonce. Prefer `encrypt` under `std`.
///
/// # Panics
///
/// If `plaintext` is longer than ChaCha20-Poly1305 allows (`(2^32 - 1) * 64` bytes, about
/// 256 GiB).
pub fn encrypt_deterministic(
    pk: &PublicKey,
    plaintext: &[u8],
    aad: &[u8],
    m: &[u8; ENCAPS_SEED_BYTES],
) -> PkeCiphertext {
    let (kem_ct, mut ctx) = hpke::setup_base_s_deterministic(pk, INFO, m);
    let mut body = plaintext.to_vec();
    let tag = ctx
        .seal_in_place_detached(aad, &mut body)
        .expect("plaintext exceeds the ChaCha20-Poly1305 length limit");
    PkeCiphertext { kem_ct, body, tag }
}

/// Encrypt `plaintext` with associated data `aad`, using OS CSPRNG entropy.
///
/// # Panics
///
/// As `encrypt_deterministic`.
#[cfg(feature = "std")]
pub fn encrypt(pk: &PublicKey, plaintext: &[u8], aad: &[u8]) -> Result<PkeCiphertext, RngError> {
    let mut m = os_random_96()?;
    let ct = encrypt_deterministic(pk, plaintext, aad, &m);
    zeroize_bytes(&mut m);
    Ok(ct)
}

/// Decrypt with the unmasked secret key. Returns `None` if anything (enc, body, tag, aad, key)
/// does not match.
/// The plaintext is wiped on drop.
pub fn decrypt(sk: &SecretKey, ct: &PkeCiphertext, aad: &[u8]) -> Option<ZeroizingBytes> {
    let mut ctx = hpke::setup_base_r(&ct.kem_ct, sk, INFO);
    open(&mut ctx, ct, aad)
}

/// Decrypt with the 3-share (second-order) masked, fault-checked decapsulation and
/// caller-supplied entropy, then the same HPKE key schedule. `Err` reports a detected fault;
/// `Ok(None)` an authentication failure.
pub fn decrypt_masked_dfa(
    msk: &mut MaskedSecretKey,
    ct: &PkeCiphertext,
    aad: &[u8],
    fresh_entropy: &[u8; 32],
) -> Result<Option<ZeroizingBytes>, FaultError> {
    let shared_secret = decaps_masked_dfa(msk, &ct.kem_ct, fresh_entropy)?;
    let mut ctx = RecipientContext::from_shared_secret(msk.params(), &shared_secret, INFO);
    Ok(open(&mut ctx, ct, aad))
}

/// Decrypt with the 3-share (second-order) masked, fault-checked decapsulation and OS CSPRNG
/// entropy, then the same HPKE key schedule. `Err` reports a detected fault or an RNG failure
/// (`FaultError::RngFailure`); `Ok(None)` an authentication failure.
#[cfg(feature = "std")]
pub fn decrypt_masked(
    msk: &mut MaskedSecretKey,
    ct: &PkeCiphertext,
    aad: &[u8],
) -> Result<Option<ZeroizingBytes>, FaultError> {
    let shared_secret = decaps_masked_os(msk, &ct.kem_ct)?;
    let mut ctx = RecipientContext::from_shared_secret(msk.params(), &shared_secret, INFO);
    Ok(open(&mut ctx, ct, aad))
}

/// `ContextR.Open(aad, body || tag)`; the tag is checked before anything is decrypted.
fn open(ctx: &mut RecipientContext, ct: &PkeCiphertext, aad: &[u8]) -> Option<ZeroizingBytes> {
    let mut buf = ct.body.clone();
    // On error `buf` still holds the ciphertext, which is not secret.
    ctx.open_in_place_detached(aad, &mut buf, &ct.tag).ok()?;
    Some(ZeroizingBytes::new(buf))
}
