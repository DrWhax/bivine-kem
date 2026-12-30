//! ChaCha20, Poly1305 and the AEAD_CHACHA20_POLY1305 construction (RFC 8439), with no
//! dependencies. Everything except the `Vec`-returning convenience methods works without `alloc`.
//!
//! This is the AEAD of the HPKE layer (`crate::hpke`, aead_id `0x0003`).
//!
//! - ChaCha20 uses only 32-bit additions, XORs and rotations, so it runs in constant time.
//! - Poly1305 uses 26-bit limbs and 32x32->64-bit products (the "donna-32" layout), with a
//!   branch-free final reduction. On targets whose multiplier has data-dependent timing (for
//!   example some Cortex-M3 `UMULL` implementations) this is not constant time.
//! - Decryption checks the tag in constant time before it decrypts anything; on a bad tag the
//!   buffer still holds the ciphertext.
//! - Keys, one-time Poly1305 keys, keystream blocks and MAC state are wiped after use.
//!
//! Tested against RFC 8439 Sections 2.3.2, 2.4.2, 2.5.2, 2.6.2, 2.8.2 and Appendix A.3 and A.5
//! (see `tests/hpke_rfc_vectors.rs`).

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::field::{zeroize_bytes, zeroize_u32};

/// ChaCha20 / AEAD key length in bytes (HPKE `Nk`).
pub const KEY_LEN: usize = 32;
/// ChaCha20 / AEAD nonce length in bytes (HPKE `Nn`).
pub const NONCE_LEN: usize = 12;
/// Poly1305 / AEAD tag length in bytes (HPKE `Nt`).
pub const TAG_LEN: usize = 16;
/// Largest plaintext AEAD_CHACHA20_POLY1305 accepts: `(2^32 - 1) * 64` bytes (RFC 8439, Section 2.8).
pub const MAX_PLAINTEXT_LEN: u64 = (u32::MAX as u64) * 64;

const SIGMA: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];

/// AEAD failure.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AeadError {
    /// The authentication tag did not verify.
    InvalidTag,
    /// The message needs more keystream blocks than the 32-bit block counter allows.
    MessageTooLong,
}

impl core::fmt::Display for AeadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidTag => f.write_str("ChaCha20-Poly1305 authentication failed"),
            Self::MessageTooLong => f.write_str("message exceeds the ChaCha20 block counter"),
        }
    }
}

impl core::error::Error for AeadError {}

#[inline(always)]
fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline(always)]
fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

/// ChaCha20 initial state for `(key, counter, nonce)` (RFC 8439, Section 2.3).
fn init_state(key: &[u8; KEY_LEN], counter: u32, nonce: &[u8; NONCE_LEN]) -> [u32; 16] {
    let mut s = [0u32; 16];
    s[..4].copy_from_slice(&SIGMA);
    for i in 0..8 {
        s[4 + i] = le32(&key[4 * i..]);
    }
    s[12] = counter;
    for i in 0..3 {
        s[13 + i] = le32(&nonce[4 * i..]);
    }
    s
}

/// One ChaCha20 block from a prepared input state.
fn block_from_state(input: &[u32; 16], out: &mut [u8; 64]) {
    let mut x = *input;
    for _ in 0..10 {
        quarter_round(&mut x, 0, 4, 8, 12);
        quarter_round(&mut x, 1, 5, 9, 13);
        quarter_round(&mut x, 2, 6, 10, 14);
        quarter_round(&mut x, 3, 7, 11, 15);
        quarter_round(&mut x, 0, 5, 10, 15);
        quarter_round(&mut x, 1, 6, 11, 12);
        quarter_round(&mut x, 2, 7, 8, 13);
        quarter_round(&mut x, 3, 4, 9, 14);
    }
    for i in 0..16 {
        out[4 * i..4 * i + 4].copy_from_slice(&x[i].wrapping_add(input[i]).to_le_bytes());
    }
    zeroize_u32(&mut x);
}

/// The ChaCha20 block function (RFC 8439, Section 2.3): 64 bytes of keystream.
pub fn chacha20_block(key: &[u8; KEY_LEN], counter: u32, nonce: &[u8; NONCE_LEN]) -> [u8; 64] {
    let mut state = init_state(key, counter, nonce);
    let mut out = [0u8; 64];
    block_from_state(&state, &mut out);
    zeroize_u32(&mut state);
    out
}

/// ChaCha20 encryption / decryption in place (RFC 8439, Section 2.4), starting at block
/// `initial_counter`. Fails, without touching `data`, if the block counter would wrap.
pub fn chacha20_xor_in_place(
    key: &[u8; KEY_LEN],
    initial_counter: u32,
    nonce: &[u8; NONCE_LEN],
    data: &mut [u8],
) -> Result<(), AeadError> {
    let blocks = (data.len() as u64).div_ceil(64);
    let available = u64::from(u32::MAX - initial_counter) + 1;
    if blocks > available {
        return Err(AeadError::MessageTooLong);
    }
    let mut state = init_state(key, initial_counter, nonce);
    let mut ks = [0u8; 64];
    for chunk in data.chunks_mut(64) {
        block_from_state(&state, &mut ks);
        for (b, k) in chunk.iter_mut().zip(ks.iter()) {
            *b ^= k;
        }
        state[12] = state[12].wrapping_add(1);
    }
    zeroize_bytes(&mut ks);
    zeroize_u32(&mut state);
    Ok(())
}

/// Incremental Poly1305 one-time authenticator (RFC 8439, Section 2.5).
///
/// The 32-byte key `r || s` MUST be used for one message only.
#[derive(Clone)]
pub struct Poly1305 {
    r: [u32; 5],
    pad: [u32; 4],
    h: [u32; 5],
    buf: [u8; 16],
    buf_len: usize,
}

impl core::fmt::Debug for Poly1305 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Poly1305([REDACTED])")
    }
}

const MASK26: u32 = 0x03ff_ffff;


/// 32×32→64-bit product of two Poly1305 limbs, whose operands depend on the secret key `r`.
///
/// On 64-bit targets with a hardware multiply this is a native multiply. On 32-bit targets a `u64` product compiles to
/// `UMULL`/`UMLAL`, which terminate early on Cortex-M3 and so take a data-dependent number of
/// cycles; there the product is built from four 16×16→32 `MUL`s (single-cycle on that core)
/// and additions. The halves pass through [`crate::ct::opaque`] so LLVM cannot fuse them back
/// into a long multiply. `scripts/audit_asm.py --target thumbv7m-none-eabi` checks this.
#[inline(always)]
fn mul32x32(a: u32, b: u32) -> u64 {
    #[cfg(all(
        target_pointer_width = "64",
        not(all(target_arch = "riscv64", not(target_feature = "m")))
    ))]
    {
        u64::from(a) * u64::from(b)
    }
    #[cfg(not(all(
        target_pointer_width = "64",
        not(all(target_arch = "riscv64", not(target_feature = "m")))
    )))]
    {
        mul32x32_split(a, b)
    }
}

/// The 32-bit path of [`mul32x32`] (also used on riscv64 without M), compiled on every target
/// so host tests cover it.
#[cfg_attr(
    all(target_pointer_width = "64", not(all(target_arch = "riscv64", not(target_feature = "m")))),
    allow(dead_code)
)]
#[inline(always)]
fn mul32x32_split(a: u32, b: u32) -> u64 {
    use crate::ct::opaque;
    let (a0, a1) = (opaque(a & 0xffff), opaque(a >> 16));
    let (b0, b1) = (opaque(b & 0xffff), opaque(b >> 16));
    let lo = mul16x16(a0, b0);
    let hi = mul16x16(a1, b1);
    let mid = u64::from(mul16x16(a0, b1)) + u64::from(mul16x16(a1, b0));
    u64::from(lo) + (mid << 16) + (u64::from(hi) << 32)
}

/// 16×16→32-bit product. A hardware `MUL` where one exists. On RISC-V without the M extension
/// a `u32` product is a call to `__mulsi3`, a shift-and-add loop whose length depends on the
/// operands, so there the product is a fixed 16-step masked shift-and-add instead (the masks pass
/// through `black_box` so LLVM cannot turn them back into a branch or a multiply).
#[cfg(not(all(any(target_arch = "riscv32", target_arch = "riscv64"), not(target_feature = "m"))))]
#[inline(always)]
fn mul16x16(a: u32, b: u32) -> u32 {
    a * b
}

#[cfg(all(any(target_arch = "riscv32", target_arch = "riscv64"), not(target_feature = "m")))]
#[inline(always)]
fn mul16x16(a: u32, b: u32) -> u32 {
    let mut r = 0u32;
    let mut i = 0;
    while i < 16 {
        let mask = core::hint::black_box(0u32.wrapping_sub((b >> i) & 1));
        r = r.wrapping_add((a << i) & mask);
        i += 1;
    }
    r
}

impl Poly1305 {
    /// Key the authenticator with the one-time key `r || s`; `r` is clamped here.
    pub fn new(key: &[u8; 32]) -> Self {
        Self {
            r: [
                le32(&key[0..]) & 0x03ff_ffff,
                (le32(&key[3..]) >> 2) & 0x03ff_ff03,
                (le32(&key[6..]) >> 4) & 0x03ff_c0ff,
                (le32(&key[9..]) >> 6) & 0x03f0_3fff,
                (le32(&key[12..]) >> 8) & 0x000f_ffff,
            ],
            pad: [
                le32(&key[16..]),
                le32(&key[20..]),
                le32(&key[24..]),
                le32(&key[28..]),
            ],
            h: [0; 5],
            buf: [0; 16],
            buf_len: 0,
        }
    }

    /// Absorb one 16-byte block; `hibit` is `1 << 24` for full blocks and 0 for the padded
    /// final partial block (which already carries its `0x01` byte).
    fn block(&mut self, m: &[u8; 16], hibit: u32) {
        let [r0, r1, r2, r3, r4] = self.r;
        let (s1, s2, s3, s4) = (r1 * 5, r2 * 5, r3 * 5, r4 * 5);
        let [mut h0, mut h1, mut h2, mut h3, mut h4] = self.h;

        h0 += le32(&m[0..]) & MASK26;
        h1 += (le32(&m[3..]) >> 2) & MASK26;
        h2 += (le32(&m[6..]) >> 4) & MASK26;
        h3 += (le32(&m[9..]) >> 6) & MASK26;
        h4 += (le32(&m[12..]) >> 8) | hibit;

        let w = mul32x32;
        let d0 = w(h0, r0) + w(h1, s4) + w(h2, s3) + w(h3, s2) + w(h4, s1);
        let mut d1 = w(h0, r1) + w(h1, r0) + w(h2, s4) + w(h3, s3) + w(h4, s2);
        let mut d2 = w(h0, r2) + w(h1, r1) + w(h2, r0) + w(h3, s4) + w(h4, s3);
        let mut d3 = w(h0, r3) + w(h1, r2) + w(h2, r1) + w(h3, r0) + w(h4, s4);
        let mut d4 = w(h0, r4) + w(h1, r3) + w(h2, r2) + w(h3, r1) + w(h4, r0);

        let mut c = d0 >> 26;
        h0 = (d0 as u32) & MASK26;
        d1 += c;
        c = d1 >> 26;
        h1 = (d1 as u32) & MASK26;
        d2 += c;
        c = d2 >> 26;
        h2 = (d2 as u32) & MASK26;
        d3 += c;
        c = d3 >> 26;
        h3 = (d3 as u32) & MASK26;
        d4 += c;
        c = d4 >> 26;
        h4 = (d4 as u32) & MASK26;
        // `c * 5` as a shift and an add: a 64-bit multiply would be `UMLAL` on 32-bit Arm.
        let t = u64::from(h0) + crate::ct::opaque(c << 2) + c;
        h0 = (t as u32) & MASK26;
        h1 += (t >> 26) as u32;

        self.h = [h0, h1, h2, h3, h4];
    }

    /// Absorb message bytes.
    pub fn update(&mut self, mut data: &[u8]) {
        if self.buf_len > 0 {
            let take = core::cmp::min(16 - self.buf_len, data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < 16 {
                return;
            }
            let b = self.buf;
            self.block(&b, 1 << 24);
            self.buf_len = 0;
        }
        let (blocks, rest) = data.as_chunks::<16>();
        for b in blocks {
            self.block(b, 1 << 24);
        }
        self.buf[..rest.len()].copy_from_slice(rest);
        self.buf_len = rest.len();
    }

    /// Absorb `data`, then zero bytes up to the next 16-byte boundary (`pad16` in RFC 8439,
    /// Section 2.8). Only meaningful when the absorbed length so far is a multiple of 16.
    fn update_padded(&mut self, data: &[u8]) {
        self.update(data);
        if self.buf_len > 0 {
            const ZEROS: [u8; 16] = [0u8; 16];
            let fill = 16 - self.buf_len;
            self.update(&ZEROS[..fill]);
        }
    }

    /// Return the 16-byte tag. The state is wiped on drop.
    pub fn finalize(mut self) -> [u8; TAG_LEN] {
        if self.buf_len > 0 {
            let mut last = [0u8; 16];
            last[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
            last[self.buf_len] = 1;
            self.block(&last, 0);
            zeroize_bytes(&mut last);
        }
        let [mut h0, mut h1, mut h2, mut h3, mut h4] = self.h;

        // Fully carry h.
        let mut c = h1 >> 26;
        h1 &= MASK26;
        h2 += c;
        c = h2 >> 26;
        h2 &= MASK26;
        h3 += c;
        c = h3 >> 26;
        h3 &= MASK26;
        h4 += c;
        c = h4 >> 26;
        h4 &= MASK26;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= MASK26;
        h1 += c;

        // g = h + 5 - 2^130; use g when h >= p = 2^130 - 5 (branch-free select).
        let mut g0 = h0.wrapping_add(5);
        c = g0 >> 26;
        g0 &= MASK26;
        let mut g1 = h1.wrapping_add(c);
        c = g1 >> 26;
        g1 &= MASK26;
        let mut g2 = h2.wrapping_add(c);
        c = g2 >> 26;
        g2 &= MASK26;
        let mut g3 = h3.wrapping_add(c);
        c = g3 >> 26;
        g3 &= MASK26;
        let mut g4 = h4.wrapping_add(c).wrapping_sub(1 << 26);

        let use_g = core::hint::black_box((g4 >> 31).wrapping_sub(1));
        g0 &= use_g;
        g1 &= use_g;
        g2 &= use_g;
        g3 &= use_g;
        g4 &= use_g;
        let keep_h = !use_g;
        h0 = (h0 & keep_h) | g0;
        h1 = (h1 & keep_h) | g1;
        h2 = (h2 & keep_h) | g2;
        h3 = (h3 & keep_h) | g3;
        h4 = (h4 & keep_h) | g4;

        // h mod 2^128, as four 32-bit words.
        let w0 = h0 | (h1 << 26);
        let w1 = (h1 >> 6) | (h2 << 20);
        let w2 = (h2 >> 12) | (h3 << 14);
        let w3 = (h3 >> 18) | (h4 << 8);

        // tag = (h + s) mod 2^128.
        let mut f = u64::from(w0) + u64::from(self.pad[0]);
        let t0 = f as u32;
        f = u64::from(w1) + u64::from(self.pad[1]) + (f >> 32);
        let t1 = f as u32;
        f = u64::from(w2) + u64::from(self.pad[2]) + (f >> 32);
        let t2 = f as u32;
        f = u64::from(w3) + u64::from(self.pad[3]) + (f >> 32);
        let t3 = f as u32;

        let mut tag = [0u8; TAG_LEN];
        tag[0..4].copy_from_slice(&t0.to_le_bytes());
        tag[4..8].copy_from_slice(&t1.to_le_bytes());
        tag[8..12].copy_from_slice(&t2.to_le_bytes());
        tag[12..16].copy_from_slice(&t3.to_le_bytes());
        tag
    }

    /// One-shot Poly1305 tag of `msg` under the one-time key `key`.
    pub fn mac(key: &[u8; 32], msg: &[u8]) -> [u8; TAG_LEN] {
        let mut p = Self::new(key);
        p.update(msg);
        p.finalize()
    }
}

impl Drop for Poly1305 {
    fn drop(&mut self) {
        zeroize_u32(&mut self.r);
        zeroize_u32(&mut self.pad);
        zeroize_u32(&mut self.h);
        zeroize_bytes(&mut self.buf);
        self.buf_len = 0;
    }
}

/// Poly1305 one-time key generation from ChaCha20 block 0 (RFC 8439, Section 2.6).
pub fn poly1305_key_gen(key: &[u8; KEY_LEN], nonce: &[u8; NONCE_LEN]) -> [u8; 32] {
    let mut block = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block[..32]);
    zeroize_bytes(&mut block);
    otk
}

/// Constant-time equality of two tags.
#[inline]
fn ct_eq_tag(a: &[u8; TAG_LEN], b: &[u8; TAG_LEN]) -> bool {
    let mut diff = 0u8;
    for i in 0..TAG_LEN {
        diff |= a[i] ^ b[i];
    }
    core::hint::black_box(diff) == 0
}

/// AEAD_CHACHA20_POLY1305 (RFC 8439, Section 2.8) under one key. The key is wiped on drop.
#[derive(Clone)]
pub struct ChaCha20Poly1305 {
    key: [u8; KEY_LEN],
}

impl core::fmt::Debug for ChaCha20Poly1305 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("ChaCha20Poly1305([REDACTED])")
    }
}

impl ChaCha20Poly1305 {
    pub fn new(key: &[u8; KEY_LEN]) -> Self {
        Self { key: *key }
    }

    /// Poly1305 tag over `aad || pad16(aad) || ct || pad16(ct) || LE64(len(aad)) || LE64(len(ct))`.
    fn tag(otk: &[u8; 32], aad: &[u8], ct: &[u8]) -> [u8; TAG_LEN] {
        let mut mac = Poly1305::new(otk);
        mac.update_padded(aad);
        mac.update_padded(ct);
        let mut lens = [0u8; 16];
        lens[..8].copy_from_slice(&(aad.len() as u64).to_le_bytes());
        lens[8..].copy_from_slice(&(ct.len() as u64).to_le_bytes());
        mac.update(&lens);
        mac.finalize()
    }

    /// Encrypt `buffer` in place and return the tag. On error `buffer` is unchanged.
    pub fn encrypt_in_place_detached(
        &self,
        nonce: &[u8; NONCE_LEN],
        aad: &[u8],
        buffer: &mut [u8],
    ) -> Result<[u8; TAG_LEN], AeadError> {
        let _dit = crate::ct::DitGuard::new();
        if buffer.len() as u64 > MAX_PLAINTEXT_LEN {
            return Err(AeadError::MessageTooLong);
        }
        chacha20_xor_in_place(&self.key, 1, nonce, buffer)?;
        let mut otk = poly1305_key_gen(&self.key, nonce);
        let tag = Self::tag(&otk, aad, buffer);
        zeroize_bytes(&mut otk);
        Ok(tag)
    }

    /// Check `tag` in constant time and, only if it verifies, decrypt `buffer` in place.
    /// On error `buffer` still holds the ciphertext.
    pub fn decrypt_in_place_detached(
        &self,
        nonce: &[u8; NONCE_LEN],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8; TAG_LEN],
    ) -> Result<(), AeadError> {
        let _dit = crate::ct::DitGuard::new();
        if buffer.len() as u64 > MAX_PLAINTEXT_LEN {
            return Err(AeadError::InvalidTag);
        }
        let mut otk = poly1305_key_gen(&self.key, nonce);
        let mut expected = Self::tag(&otk, aad, buffer);
        zeroize_bytes(&mut otk);
        let ok = ct_eq_tag(&expected, tag);
        zeroize_bytes(&mut expected);
        if !ok {
            return Err(AeadError::InvalidTag);
        }
        chacha20_xor_in_place(&self.key, 1, nonce, buffer)
    }

    /// Encrypt and return `ciphertext || tag` (`plaintext.len() + 16` bytes).
    #[cfg(feature = "alloc")]
    pub fn encrypt(
        &self,
        nonce: &[u8; NONCE_LEN],
        aad: &[u8],
        plaintext: &[u8],
    ) -> Result<Vec<u8>, AeadError> {
        if plaintext.len() as u64 > MAX_PLAINTEXT_LEN {
            return Err(AeadError::MessageTooLong);
        }
        let mut out = Vec::with_capacity(plaintext.len() + TAG_LEN);
        out.extend_from_slice(plaintext);
        let tag = self.encrypt_in_place_detached(nonce, aad, &mut out)?;
        out.extend_from_slice(&tag);
        Ok(out)
    }

    /// Verify and decrypt `ciphertext || tag`.
    #[cfg(feature = "alloc")]
    pub fn decrypt(
        &self,
        nonce: &[u8; NONCE_LEN],
        aad: &[u8],
        ciphertext: &[u8],
    ) -> Result<Vec<u8>, AeadError> {
        if ciphertext.len() < TAG_LEN {
            return Err(AeadError::InvalidTag);
        }
        let (body, tag) = ciphertext.split_at(ciphertext.len() - TAG_LEN);
        let tag: &[u8; TAG_LEN] = tag.try_into().expect("16-byte tag");
        let mut out = body.to_vec();
        self.decrypt_in_place_detached(nonce, aad, &mut out, tag)?;
        Ok(out)
    }
}

impl Drop for ChaCha20Poly1305 {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.key);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn split_multiply_matches_native() {
        let edge = [0u32, 1, 0xffff, 0x1_0000, 0x03ff_ffff, 0x13ff_fffb, 0x7fff_ffff, u32::MAX];
        for &a in &edge {
            for &b in &edge {
                assert_eq!(super::mul32x32_split(a, b), u64::from(a) * u64::from(b));
            }
        }
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..100_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let (a, b) = (x as u32, (x >> 32) as u32);
            assert_eq!(super::mul32x32_split(a, b), u64::from(a) * u64::from(b));
        }
    }
}
