//! BiVine-PKE: IND-CCA2 Post-Quantum Public-Key Encryption for arbitrary-length
//! messages via Cramer-Shoup KEM-DEM composition over BiVine-KEM + SHAKE256 AEAD.

use alloc::vec;
use alloc::vec::Vec;

use crate::field::{ZeroizingBytes, ct_eq_bytes, zeroize_bytes};
use crate::kem::{Ciphertext as KemCiphertext, PublicKey, SecretKey, decaps, encaps_deterministic};
#[cfg(feature = "std")]
use crate::masked::decaps_masked_os;
use crate::masked::{FaultError, MaskedSecretKey, decaps_masked_dfa};
use crate::params::{ENCAPS_SEED_BYTES, Params};
#[cfg(feature = "std")]
use crate::rng::{RngError, os_random_96};
use crate::xof::{Shake256, shake256_32};

/// Authenticated PKE ciphertext wrapping a BiVine-KEM ciphertext, encrypted payload,
/// and a 256-bit authentication tag.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PkeCiphertext {
    pub kem_ct: KemCiphertext,
    pub body: Vec<u8>,
    pub tag: [u8; 32],
}

impl PkeCiphertext {
    /// Serialize `PkeCiphertext` as `[kem_ct_bytes || tag(32B) || body]`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let kem_b = self.kem_ct.to_bytes();
        let mut out = Vec::with_capacity(kem_b.len() + 32 + self.body.len());
        out.extend_from_slice(&kem_b);
        out.extend_from_slice(&self.tag);
        out.extend_from_slice(&self.body);
        out
    }

    /// Deserialize `PkeCiphertext` for parameter set `params`.
    pub fn from_bytes(params: Params, bytes: &[u8]) -> Option<Self> {
        if !params.validate() {
            return None;
        }
        let kem_len = params.ct_bytes();
        if bytes.len() < kem_len + 32 {
            return None;
        }
        let kem_ct = KemCiphertext::from_bytes(params, &bytes[..kem_len])?;
        let mut tag = [0u8; 32];
        tag.copy_from_slice(&bytes[kem_len..kem_len + 32]);
        let body = bytes[kem_len + 32..].to_vec();
        Some(Self { kem_ct, body, tag })
    }
}

fn derive_dem_keys(
    params_id: u8,
    pk_hash: &[u8; 32],
    ss: &[u8; 32],
    kem_ct_bytes: &[u8],
) -> ([u8; 32], [u8; 32]) {
    let mut xof = Shake256::new();
    xof.update(b"BiVine-DEM");
    xof.update(&[params_id]);
    xof.update(pk_hash);
    xof.update(ss);
    xof.update(&(kem_ct_bytes.len() as u64).to_le_bytes());
    xof.update(kem_ct_bytes);
    let k_enc = xof.squeeze_32();
    let k_mac = xof.squeeze_32();
    (k_enc, k_mac)
}

fn xor_keystream(k_enc: &[u8; 32], data: &[u8]) -> Vec<u8> {
    let mut xof = Shake256::new();
    xof.update(b"BiVine-STREAM");
    xof.update(k_enc);
    let mut ks = vec![0u8; data.len()];
    xof.squeeze(&mut ks);
    for (b, k) in ks.iter_mut().zip(data.iter()) {
        *b ^= *k;
    }
    ks
}

fn compute_tag(
    params_id: u8,
    pk_hash: &[u8; 32],
    k_mac: &[u8; 32],
    kem_ct_bytes: &[u8],
    aad: &[u8],
    body: &[u8],
) -> [u8; 32] {
    let kem_len = (kem_ct_bytes.len() as u64).to_le_bytes();
    let aad_len = (aad.len() as u64).to_le_bytes();
    let body_len = (body.len() as u64).to_le_bytes();
    shake256_32(
        b"BiVine-MAC",
        &[
            &[params_id],
            pk_hash,
            k_mac,
            &kem_len,
            kem_ct_bytes,
            &aad_len,
            aad,
            &body_len,
            body,
        ],
    )
}

/// Encrypt an arbitrary-length plaintext with associated data `aad` using a 96-byte (768-bit) random seed `m`.
pub fn encrypt_deterministic(
    pk: &PublicKey,
    plaintext: &[u8],
    aad: &[u8],
    m: &[u8; ENCAPS_SEED_BYTES],
) -> PkeCiphertext {
    let pk_hash = pk.hash();
    let (kem_ct, ss) = encaps_deterministic(pk, m);
    let kem_ct_bytes = kem_ct.to_bytes();
    let (mut k_enc, mut k_mac) = derive_dem_keys(pk.params.id, &pk_hash, ss.as_bytes(), &kem_ct_bytes);
    let body = xor_keystream(&k_enc, plaintext);
    let tag = compute_tag(pk.params.id, &pk_hash, &k_mac, &kem_ct_bytes, aad, &body);
    drop(ss);
    zeroize_bytes(&mut k_enc);
    zeroize_bytes(&mut k_mac);
    PkeCiphertext { kem_ct, body, tag }
}

/// Encrypt an arbitrary-length plaintext with associated data `aad` using OS CSPRNG entropy.
#[cfg(feature = "std")]
pub fn encrypt(
    pk: &PublicKey,
    plaintext: &[u8],
    aad: &[u8],
) -> Result<PkeCiphertext, RngError> {
    let mut m = os_random_96()?;
    let ct = encrypt_deterministic(pk, plaintext, aad, &m);
    zeroize_bytes(&mut m);
    Ok(ct)
}

/// Decrypt an authenticated BiVine-PKE ciphertext. Returns `None` on any tampering.
/// The plaintext is zeroized on `Drop`.
pub fn decrypt(sk: &SecretKey, ct: &PkeCiphertext, aad: &[u8]) -> Option<ZeroizingBytes> {
    let ss = decaps(sk, &ct.kem_ct);
    decrypt_with_ss(sk.params.id, &sk.pk_hash, ss.as_bytes(), ct, aad)
}

/// 2nd-order (3-share, $2$-SNI) DPA-masked & 5-layer infective-CFI DFA-hardened PKE decryption
/// (caller-supplied entropy).
pub fn decrypt_masked_dfa(
    msk: &mut MaskedSecretKey,
    ct: &PkeCiphertext,
    aad: &[u8],
    fresh_entropy: &[u8; 32],
) -> Result<Option<ZeroizingBytes>, FaultError> {
    let ss = decaps_masked_dfa(msk, &ct.kem_ct, fresh_entropy)?;
    Ok(decrypt_with_ss(msk.params.id, &msk.pk_hash, ss.as_bytes(), ct, aad))
}

/// 2nd-order (3-share, $2$-SNI) DPA-masked & 5-layer infective-CFI DFA-hardened PKE decryption
/// using OS CSPRNG entropy.
#[cfg(feature = "std")]
pub fn decrypt_masked(
    msk: &mut MaskedSecretKey,
    ct: &PkeCiphertext,
    aad: &[u8],
) -> Result<Option<ZeroizingBytes>, FaultError> {
    let ss = decaps_masked_os(msk, &ct.kem_ct)?;
    Ok(decrypt_with_ss(msk.params.id, &msk.pk_hash, ss.as_bytes(), ct, aad))
}

fn decrypt_with_ss(
    params_id: u8,
    pk_hash: &[u8; 32],
    ss: &[u8; 32],
    ct: &PkeCiphertext,
    aad: &[u8],
) -> Option<ZeroizingBytes> {
    let kem_ct_bytes = ct.kem_ct.to_bytes();
    let (mut k_enc, mut k_mac) = derive_dem_keys(params_id, pk_hash, ss, &kem_ct_bytes);
    let mut expected_tag = compute_tag(params_id, pk_hash, &k_mac, &kem_ct_bytes, aad, &ct.body);
    let valid = ct_eq_bytes(&ct.tag, &expected_tag);
    let out = if valid {
        Some(ZeroizingBytes::new(xor_keystream(&k_enc, &ct.body)))
    } else {
        None
    };
    zeroize_bytes(&mut expected_tag);
    zeroize_bytes(&mut k_enc);
    zeroize_bytes(&mut k_mac);
    out
}
