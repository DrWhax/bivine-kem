//! Rust <-> Lean (via `inlean`) differential tests of the `GF(2^8)` primitives in
//! `bivine_inlean::gf256` against an independent reference written here: schoolbook carry-less
//! multiplication followed by long-division reduction modulo `x^8 + x^4 + x^3 + x + 1`
//! (`0x11B`). The reference branches on its inputs; it is a test oracle, not constant time.

use bivine_inlean::{
    gf_add_verified, gf_inv_verified, gf_isw_mul_verified, gf_isw_mul3_verified,
    gf_isw_refresh_verified, gf_mul_verified, gf_row_elim_verified, gf_xtime_verified,
};

const POLY: u16 = 0x11B;

/// Carry-less product of two bytes (degree <= 14).
fn clmul_ref(a: u8, b: u8) -> u16 {
    let mut acc = 0u16;
    for i in 0..8 {
        if (b >> i) & 1 == 1 {
            acc ^= (a as u16) << i;
        }
    }
    acc
}

/// Remainder of a polynomial of degree <= 14 modulo `0x11B`, by long division.
fn reduce_ref(mut p: u16) -> u8 {
    for deg in (8..15).rev() {
        if (p >> deg) & 1 == 1 {
            p ^= POLY << (deg - 8);
        }
    }
    assert!(p < 256);
    p as u8
}

fn mul_ref(a: u8, b: u8) -> u8 {
    reduce_ref(clmul_ref(a, b))
}

/// SplitMix64 PRNG for reproducible random inputs.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn byte(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.byte()).collect()
    }
}

#[test]
fn test_gf256_fips197_vectors() {
    // FIPS-197 Section 4.2: {57} . {83} = {c1}, {57} . {13} = {fe}; Section 4.2.1: xtime chain.
    assert_eq!(gf_mul_verified(0x57, 0x83), 0xC1);
    assert_eq!(gf_mul_verified(0x83, 0x57), 0xC1);
    assert_eq!(gf_mul_verified(0x57, 0x13), 0xFE);
    assert_eq!(gf_xtime_verified(0x57), 0xAE);
    assert_eq!(gf_xtime_verified(0xAE), 0x47);
    assert_eq!(gf_xtime_verified(0x47), 0x8E);
    assert_eq!(gf_xtime_verified(0x8E), 0x07);
    assert_eq!(gf_add_verified(0x57, 0x83), 0xD4);
    // FIPS-197 Section 4.4 / Figure 7 (S-box input inverses): {53}^-1 = {ca}.
    assert_eq!(gf_inv_verified(0x53), 0xCA);
    assert_eq!(mul_ref(0x57, 0x83), 0xC1);
    assert_eq!(mul_ref(0x57, 0x13), 0xFE);
}

#[test]
fn test_gf256_all_65536_products_add_xtime() {
    for a in 0..=255u8 {
        assert_eq!(gf_xtime_verified(a), mul_ref(a, 2), "xtime({a:#04x})");
        for b in 0..=255u8 {
            assert_eq!(gf_mul_verified(a, b), mul_ref(a, b), "{a:#04x} * {b:#04x}");
            assert_eq!(gf_add_verified(a, b), a ^ b);
        }
    }
}

#[test]
fn test_gf256_inverse_of_every_byte() {
    assert_eq!(gf_inv_verified(0), 0);
    let mut seen = [false; 256];
    for a in 1..=255u8 {
        let inv = gf_inv_verified(a);
        assert_eq!(mul_ref(a, inv), 1, "inv({a:#04x}) = {inv:#04x}");
        // The inverse is the unique b with a * b = 1 (brute force).
        let unique: Vec<u8> = (1..=255u8).filter(|&b| mul_ref(a, b) == 1).collect();
        assert_eq!(unique, vec![inv]);
        assert!(!seen[inv as usize]);
        seen[inv as usize] = true;
    }
}

#[test]
fn test_gf256_row_elim_kernel() {
    let mut rng = Rng(0x6766_3235_3672_6f77);
    for trial in 0..2000 {
        let len = (rng.next_u64() % 80) as usize;
        let piv_len = match trial % 3 {
            0 => len,
            1 => len.saturating_sub((rng.next_u64() % 5) as usize),
            _ => len + (rng.next_u64() % 5) as usize,
        };
        let dst = rng.bytes(len);
        let piv = rng.bytes(piv_len);
        let f = rng.byte();
        let out = gf_row_elim_verified(&dst, f, &piv);
        let expect: Vec<u8> = (0..len)
            .map(|j| dst[j] ^ mul_ref(f, piv.get(j).copied().unwrap_or(0)))
            .collect();
        assert_eq!(out, expect);
        // Gauss–Jordan use: factor dst[c] / piv[c] clears column c.
        if len > 0 && piv_len >= len {
            let c = (rng.next_u64() % len as u64) as usize;
            if piv[c] != 0 {
                let factor = gf_mul_verified(dst[c], gf_inv_verified(piv[c]));
                assert_eq!(gf_row_elim_verified(&dst, factor, &piv)[c], 0);
            }
        }
    }
}

#[test]
fn test_gf256_isw_gadgets() {
    let mut rng = Rng(0x6973_775f_6766_3238);
    for _ in 0..20000 {
        let (a0, a1, b0, b1, z) = (rng.byte(), rng.byte(), rng.byte(), rng.byte(), rng.byte());
        let (c0, c1) = gf_isw_mul_verified(a0, a1, b0, b1, z);
        assert_eq!(c0, mul_ref(a0, b0) ^ z ^ mul_ref(a0, b1));
        assert_eq!(c1, mul_ref(a1, b1) ^ z ^ mul_ref(a1, b0));
        assert_eq!(c0 ^ c1, mul_ref(a0 ^ a1, b0 ^ b1));

        let (s0, s1) = gf_isw_refresh_verified(a0, a1, z);
        assert_eq!((s0, s1), (a0 ^ z, a1 ^ z));

        let (a2, b2) = (rng.byte(), rng.byte());
        let (r01, r02, r12) = (rng.byte(), rng.byte(), rng.byte());
        let (d0, (d1, d2)) = gf_isw_mul3_verified(a0, a1, a2, b0, b1, b2, r01, r02, r12);
        let z01 = r01 ^ mul_ref(a0, b1) ^ mul_ref(a1, b0);
        let z02 = r02 ^ mul_ref(a0, b2) ^ mul_ref(a2, b0);
        let z12 = r12 ^ mul_ref(a1, b2) ^ mul_ref(a2, b1);
        assert_eq!(d0, mul_ref(a0, b0) ^ r01 ^ r02);
        assert_eq!(d1, mul_ref(a1, b1) ^ z01 ^ r12);
        assert_eq!(d2, mul_ref(a2, b2) ^ z02 ^ z12);
        assert_eq!(d0 ^ d1 ^ d2, mul_ref(a0 ^ a1 ^ a2, b0 ^ b1 ^ b2));
    }
}
