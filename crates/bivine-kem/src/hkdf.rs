//! HKDF-SHA256 (RFC 5869), with no dependencies and no heap.
//!
//! `Extract` and `Expand` take their variable-length inputs as lists of slices, so that HPKE's
//! `LabeledExtract` / `LabeledExpand` (RFC 9180, Section 4) can prepend labels without
//! allocating. A single slice gives plain RFC 5869 HKDF.
//!
//! Tested against RFC 5869 Appendix A test cases 1 to 3 (see `tests/hpke_rfc_vectors.rs`).

use crate::field::zeroize_bytes;
use crate::sha256::{DIGEST_LEN, HmacSha256};

/// HKDF-SHA256 hash length `HashLen` (also HPKE's `Nh`).
pub const HASH_LEN: usize = DIGEST_LEN;
/// Largest `L` accepted by `Expand`: `255 * HashLen` bytes.
pub const MAX_OUTPUT_LEN: usize = 255 * HASH_LEN;

/// `Expand` was asked for more than `255 * HashLen` bytes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InvalidLength;

impl core::fmt::Display for InvalidLength {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("HKDF-SHA256 output length exceeds 255 * HashLen")
    }
}

impl core::error::Error for InvalidLength {}

/// Pseudorandom key produced by `Extract`. Wiped on drop.
#[derive(Clone)]
pub struct Prk([u8; HASH_LEN]);

impl core::fmt::Debug for Prk {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Prk([REDACTED])")
    }
}

impl Prk {
    /// Wrap an existing 32-byte pseudorandom key (RFC 5869 allows skipping `Extract` when the
    /// input is already uniform).
    pub const fn from_bytes(bytes: [u8; HASH_LEN]) -> Self {
        Self(bytes)
    }

    /// The raw PRK bytes.
    pub const fn as_bytes(&self) -> &[u8; HASH_LEN] {
        &self.0
    }

    /// `HKDF-Expand(PRK, info, L)` with `L = okm.len()`.
    pub fn expand(&self, info: &[u8], okm: &mut [u8]) -> Result<(), InvalidLength> {
        self.expand_multi(&[info], okm)
    }

    /// `HKDF-Expand(PRK, info_parts[0] || info_parts[1] || ..., L)` with `L = okm.len()`.
    pub fn expand_multi(&self, info_parts: &[&[u8]], okm: &mut [u8]) -> Result<(), InvalidLength> {
        if okm.len() > MAX_OUTPUT_LEN {
            return Err(InvalidLength);
        }
        let mut t = [0u8; HASH_LEN];
        let mut t_len = 0usize;
        for (i, chunk) in okm.chunks_mut(HASH_LEN).enumerate() {
            // T(i) = HMAC(PRK, T(i-1) || info || i), with T(0) empty and i in 1..=255.
            let mut mac = HmacSha256::new(&self.0);
            mac.update(&t[..t_len]);
            for part in info_parts {
                mac.update(part);
            }
            mac.update(&[(i + 1) as u8]);
            t = mac.finalize();
            t_len = HASH_LEN;
            chunk.copy_from_slice(&t[..chunk.len()]);
        }
        zeroize_bytes(&mut t);
        Ok(())
    }
}

impl Drop for Prk {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

/// `HKDF-Extract(salt, IKM)`. An empty `salt` means `HashLen` zero bytes (RFC 5869, Section 2.2).
pub fn extract(salt: &[u8], ikm: &[u8]) -> Prk {
    extract_multi(salt, &[ikm])
}

/// `HKDF-Extract(salt, ikm_parts[0] || ikm_parts[1] || ...)`.
pub fn extract_multi(salt: &[u8], ikm_parts: &[&[u8]]) -> Prk {
    // HMAC pads short keys with zeros, so an empty salt and `HashLen` zero bytes give the same
    // key block; the explicit zero salt just follows the RFC text.
    const ZERO_SALT: [u8; HASH_LEN] = [0u8; HASH_LEN];
    let key = if salt.is_empty() {
        &ZERO_SALT[..]
    } else {
        salt
    };
    let mut mac = HmacSha256::new(key);
    for part in ikm_parts {
        mac.update(part);
    }
    Prk(mac.finalize())
}

/// One-shot `HKDF(salt, IKM, info, L)` with `L = okm.len()`.
pub fn hkdf(salt: &[u8], ikm: &[u8], info: &[u8], okm: &mut [u8]) -> Result<(), InvalidLength> {
    extract(salt, ikm).expand(info, okm)
}
