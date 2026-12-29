//! Domain separation for every XOF call (SPEC.md, Section 3).
//!
//! Every XOF input starts with the header
//!
//! ```text
//! LE8(len(tag)) || tag || id
//! ```
//!
//! `tag` is ASCII, at most [`MAX_TAG_LEN`] bytes, and `id` is the parameter-set id. Because the
//! header carries the tag length, no encoded tag is a prefix of another: two inputs under
//! different tags differ inside the header, whatever bytes follow it. Every tag carries the
//! spec version (`BiVine3/`), and every header carries `id`, so no rule depends on which
//! fields a particular call happens to absorb.

use crate::xof::{Shake128, Shake256};

/// Longest allowed tag.
pub const MAX_TAG_LEN: usize = 40;
/// Longest header: length byte, tag, id byte.
pub const MAX_HEADER_LEN: usize = MAX_TAG_LEN + 2;

// --- KEM (SPEC.md, Table 4) -------------------------------------------------------------------

/// `pk_seed = SHAKE256(H(PKSEED) || pk_seed_in)`.
pub const PKSEED: &[u8] = b"BiVine3/PKSEED";
/// `s_rej, S_L, S_R` from `SHAKE256(H(KEYGEN) || pk_seed || sk_seed)`.
pub const KEYGEN: &[u8] = b"BiVine3/KEYGEN";
/// Public blocks `L_i, P_i, Q_i` from `SHAKE128(H(PUB) || pk_seed || LE32(i))`.
pub const PUB: &[u8] = b"BiVine3/PUB";
/// `pk_hash = SHAKE256(H(PKHASH) || pk_bytes)`.
pub const PKHASH: &[u8] = b"BiVine3/PKHASH";
/// Message vector `r` from the encapsulation seed.
pub const R: &[u8] = b"BiVine3/R";
/// Noise factors `U, V` from `r`.
pub const E: &[u8] = b"BiVine3/E";
/// Shared secret.
pub const SS: &[u8] = b"BiVine3/SS";
/// Implicit-rejection key.
pub const REJ: &[u8] = b"BiVine3/REJ";

// --- PKE (SPEC.md, Table 4) -------------------------------------------------------------------

/// DEM key derivation.
pub const DEM: &[u8] = b"BiVine3/DEM";
/// DEM keystream.
pub const STREAM: &[u8] = b"BiVine3/STREAM";
/// DEM tag.
pub const MAC: &[u8] = b"BiVine3/MAC";

// --- Masked and bare-metal implementations (SPEC.md, Table 5) ---------------------------------

/// Per-call seed of masked decapsulation.
pub const MASK_CALL_SEED: &[u8] = b"BiVine3/MASK-CALL-SEED";
/// Output on a detected fault.
pub const FAULT_REJ: &[u8] = b"BiVine3/FAULT-REJ";
/// Digest in the bare-metal `ValidatedSecretKey` token.
pub const BM_SK_DIGEST: &[u8] = b"BiVine3/BM-SK-DIGEST";
/// Commitment to the share-MAC matrices of a masked key.
pub const MACA_COMMIT: &[u8] = b"BiVine3/MACA-COMMIT";
/// Commitment to `s_rej` in a masked key.
pub const SREJ_COMMIT: &[u8] = b"BiVine3/SREJ-COMMIT";
/// Initial shares of a masked key.
pub const MASK3_INIT: &[u8] = b"BiVine3/MASK3-INIT";
/// Share refresh of a masked key.
pub const MASK3_REFRESH: &[u8] = b"BiVine3/MASK3-REFRESH";
/// Per-call blinding of masked decapsulation.
pub const MASK3_DECAPS: &[u8] = b"BiVine3/MASK3-DECAPS";
/// Mask streams of the ISW gadgets (one lane byte follows the seed).
pub const ISW_MASK: &[u8] = b"BiVine3/ISW-MASK";
/// Control-flow sponge, stage 1 (share-MAC check).
pub const CFI_S1: &[u8] = b"BiVine3/CFI-S1-MAC";
/// Control-flow sponge, stage 2 (Freivalds check).
pub const CFI_S2: &[u8] = b"BiVine3/CFI-S2-FREIVALDS";
/// Control-flow sponge, stage 3 (RREF).
pub const CFI_S3: &[u8] = b"BiVine3/CFI-S3-RREF";
/// Control-flow sponge, stage 4 (FO pass 2).
pub const CFI_S4: &[u8] = b"BiVine3/CFI-S4-FO-PASS2";
/// Control-flow sponge, stage 5 (dual check).
pub const CFI_S5: &[u8] = b"BiVine3/CFI-S5-DUAL-CHK";

/// Every tag above, for the prefix-freeness and length tests.
pub const ALL_TAGS: &[&[u8]] = &[
    PKSEED, KEYGEN, PUB, PKHASH, R, E, SS, REJ, DEM, STREAM, MAC, MASK_CALL_SEED, FAULT_REJ,
    BM_SK_DIGEST, MACA_COMMIT, SREJ_COMMIT, MASK3_INIT, MASK3_REFRESH, MASK3_DECAPS, ISW_MASK,
    CFI_S1, CFI_S2, CFI_S3, CFI_S4, CFI_S5,
];

/// Encoded header `LE8(len(tag)) || tag || id`.
#[derive(Clone, Copy)]
pub struct Header {
    buf: [u8; MAX_HEADER_LEN],
    len: usize,
}

impl Header {
    /// Encode the header of `tag` for parameter set `id`.
    ///
    /// Panics if `tag` is longer than [`MAX_TAG_LEN`]; every tag is a constant above.
    #[inline]
    pub const fn new(tag: &[u8], id: u8) -> Self {
        assert!(tag.len() <= MAX_TAG_LEN);
        let mut buf = [0u8; MAX_HEADER_LEN];
        buf[0] = tag.len() as u8;
        let mut i = 0;
        while i < tag.len() {
            buf[1 + i] = tag[i];
            i += 1;
        }
        buf[1 + tag.len()] = id;
        Self { buf, len: tag.len() + 2 }
    }

    /// Header bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// Header length in bytes, `len(tag) + 2`.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false`: a header holds at least the length and id bytes.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        false
    }
}

/// Header length of `tag`, for sizing fixed buffers at compile time.
#[inline]
pub const fn header_len(tag: &[u8]) -> usize {
    tag.len() + 2
}

/// SHAKE256 with the header of `tag` already absorbed.
#[inline]
pub fn shake256(tag: &[u8], id: u8) -> Shake256 {
    let mut x = Shake256::new();
    x.update(Header::new(tag, id).as_bytes());
    x
}

/// SHAKE128 with the header of `tag` already absorbed.
#[inline]
pub fn shake128(tag: &[u8], id: u8) -> Shake128 {
    let mut x = Shake128::new();
    x.update(Header::new(tag, id).as_bytes());
    x
}

/// `SHAKE256(header(tag, id) || parts[0] || parts[1] || ..., 32)`.
#[inline]
pub fn shake256_32(tag: &[u8], id: u8, parts: &[&[u8]]) -> [u8; 32] {
    let mut x = shake256(tag, id);
    for p in parts {
        x.update(p);
    }
    x.squeeze_32()
}

/// `SHAKE256(header(tag, id) || parts[0] || parts[1] || ..., 96)`.
#[inline]
pub fn shake256_96(tag: &[u8], id: u8, parts: &[&[u8]]) -> [u8; 96] {
    let mut x = shake256(tag, id);
    for p in parts {
        x.update(p);
    }
    x.squeeze_96()
}

/// Input of the public-block XOF: `header(PUB, id) || pk_seed || LE32(idx)`.
pub const PUB_INPUT_LEN: usize = header_len(PUB) + 32 + 4;

/// Build the public-block XOF input for the multi-lane SHAKE128 kernels.
#[inline]
pub fn pub_input(id: u8, pk_seed: &[u8; 32], idx: usize) -> [u8; PUB_INPUT_LEN] {
    let h = Header::new(PUB, id);
    let hl = h.len();
    let mut out = [0u8; PUB_INPUT_LEN];
    out[..hl].copy_from_slice(h.as_bytes());
    out[hl..hl + 32].copy_from_slice(pk_seed);
    out[hl + 32..].copy_from_slice(&(idx as u32).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_are_short_ascii_and_distinct() {
        for (i, a) in ALL_TAGS.iter().enumerate() {
            assert!(a.len() <= MAX_TAG_LEN);
            assert!(a.iter().all(|c| c.is_ascii_graphic()));
            assert!(a.starts_with(b"BiVine3/"));
            for b in &ALL_TAGS[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    /// No encoded header is a prefix of another header followed by any bytes.
    #[test]
    fn headers_are_prefix_free() {
        for a in ALL_TAGS {
            for b in ALL_TAGS {
                if a == b {
                    continue;
                }
                for id in [0u8, 1, 3, 5, 0x41, 0xFF] {
                    let ha = Header::new(a, id);
                    let hb = Header::new(b, id);
                    let (x, y) = (ha.as_bytes(), hb.as_bytes());
                    let m = x.len().min(y.len());
                    assert_ne!(&x[..m], &y[..m], "{:?} vs {:?}", a, b);
                }
            }
        }
    }

    #[test]
    fn header_layout() {
        let h = Header::new(b"BiVine3/R", 5);
        assert_eq!(h.as_bytes(), b"\x09BiVine3/R\x05");
        assert_eq!(pub_input(1, &[7u8; 32], 3).len(), 2 + 11 + 32 + 4);
    }
}
