//! Constant-time F₂₅₁ and GF(2⁸) kernels written for Cortex-M3 (ARMv7-M: no SIMD, no
//! carry-less multiply, single-cycle 32-bit `MUL`, variable-latency `UMULL`/`UMLAL`/`UDIV`).
//!
//! The crate is `no_std` and has no dependencies. It is compiled for `thumbv7m-none-eabi` by
//! `../cm3_cycles.py`, which estimates cycles per element from the emitted assembly, and it is
//! linked by the `f256_kernels` benchmark, whose self-test checks every kernel here against a
//! scalar reference on the host.
//!
//! Rules every kernel follows:
//! - no branch and no memory index depends on field data (lengths are public);
//! - no table of any kind (so no secret-indexed load, even on cores with caches);
//! - only 32-bit results from multiplies (`MUL`, 1 cycle and data-independent on Cortex-M3),
//!   never a 64-bit product (`UMULL`, early-terminating on Cortex-M3).
//!
//! The F₂₅₁ kernels mirror the 32-bit paths of `crates/bivine-kem/src/field.rs`
//! (`Fp::from_u32_fold16`, `csub_u32`, `from_u64`) and the scalar kernels of `simd.rs`
//! (`dot_fp_scalar`, `axpy_u32_scalar`, `ct_row_elim_scalar`).
//!
//! The GF(2⁸) field is F₂[x]/(x⁸+x⁴+x³+x+1) (0x11B, the AES polynomial).
#![cfg_attr(not(test), no_std)]

/// F₂₅₁ kernels (copies of the production 32-bit code paths).
pub mod f251 {
    /// `Fp::csub_u32`: `a - b` if `a >= b`, else `a` (branch-free).
    #[inline(always)]
    const fn csub(a: u32, b: u32) -> u32 {
        let diff = a.wrapping_sub(b);
        let mask = 0u32.wrapping_sub(diff >> 31);
        diff.wrapping_add(b & mask)
    }

    /// `Fp::from_u32_fold16`: exact `x mod 251` for every `x: u32` with 32-bit multiplies only.
    #[inline(always)]
    pub const fn from_u32_fold16(x: u32) -> u8 {
        let y1 = (x >> 16) * 25 + (x & 0xFFFF);
        let y2 = (y1 >> 16) * 25 + (y1 & 0xFFFF);
        let y3 = (y2 >> 16) * 25 + (y2 & 0xFFFF);
        let q = (y3 * 261) >> 16;
        let r = y3 - q * 251;
        csub(csub(r, 251), 251) as u8
    }

    /// `Fp::from_u64` on a 32-bit target (`2^32 = 123 mod 251`).
    #[inline(always)]
    const fn from_u64(x: u64) -> u8 {
        let lo = from_u32_fold16(x as u32) as u32;
        let hi = from_u32_fold16((x >> 32) as u32) as u32;
        from_u32_fold16(lo + hi * 123)
    }

    #[inline(always)]
    const fn mul_inline(a: u8, b: u8) -> u8 {
        from_u32_fold16(a as u32 * b as u32)
    }

    /// `Fp::mul_const` (one `MUL`, then the fold16 reduction).
    #[inline(never)]
    pub fn mul(a: u8, b: u8) -> u8 {
        mul_inline(a, b)
    }

    /// `simd::dot_fp_scalar`: u64 accumulator of 32-bit products, one reduction at the end.
    #[inline(never)]
    pub fn dot(a: &[u8], b: &[u8]) -> u8 {
        assert_eq!(a.len(), b.len());
        let mut acc: u64 = 0;
        for (&x, &y) in a.iter().zip(b) {
            acc += (x as u32 * y as u32) as u64;
        }
        from_u64(acc)
    }

    /// `simd::axpy_u32_scalar`: `dst[j] += c * src[j]` into lazy u32 accumulators
    /// (the Σ rᵢMᵢ inner loop of encaps; reduced once at the end with [`reduce_u32`]).
    #[inline(never)]
    pub fn axpy_u32(dst: &mut [u32], c: u8, src: &[u8]) {
        assert_eq!(dst.len(), src.len());
        let c = c as u32;
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = d.wrapping_add(c * s as u32);
        }
    }

    /// Final reduction of the u32 accumulators (`acc.iter().map(|&x| Fp::from_u32(x))` in kem.rs).
    #[inline(never)]
    pub fn reduce_u32(acc: &[u32], out: &mut [u8]) {
        assert_eq!(acc.len(), out.len());
        for (o, &a) in out.iter_mut().zip(acc) {
            *o = from_u32_fold16(a);
        }
    }

    /// The inner loop of `Shake128::squeeze_fp_public` (xof.rs): keep the bytes below 251 of a
    /// squeezed chunk. The branches depend on public data only. Returns the number kept.
    #[inline(never)]
    pub fn reject_public(chunk: &[u8], out: &mut [u8]) -> usize {
        let mut filled = 0;
        for &b in chunk {
            if b < 251 {
                out[filled] = b;
                filled += 1;
                if filled == out.len() {
                    break;
                }
            }
        }
        filled
    }

    /// `simd::ct_row_elim_scalar`: `dst[j] = dst[j] - f * piv[j] mod 251` (Gauss–Jordan step).
    #[inline(never)]
    pub fn row_elim(dst: &mut [u8], f: u8, piv: &[u8]) {
        assert_eq!(dst.len(), piv.len());
        for (d, &p) in dst.iter_mut().zip(piv) {
            let m = mul_inline(f, p) as u32;
            *d = csub(*d as u32 + 251 - m, 251) as u8;
        }
    }
}

/// Return `x` unchanged through an empty `asm!` block, as `ct::opaque` does in
/// `crates/bivine-kem/src/ct.rs`. Without it LLVM turns `r ^= v & mask` back into a
/// predicated `IT MI; EORMI` keyed on the secret bit (seen on thumbv7m); with it the AND and
/// EOR stay. The block emits no instruction.
#[cfg(any(target_arch = "arm", target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(always)]
fn opaque(x: u32) -> u32 {
    let mut w = x as usize;
    // SAFETY: empty assembly; reads and writes only the register holding `w`.
    unsafe { core::arch::asm!("/* {0} */", inout(reg) w, options(nomem, nostack, preserves_flags)) };
    w as u32
}

#[cfg(not(any(target_arch = "arm", target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn opaque(x: u32) -> u32 {
    core::hint::black_box(x)
}

/// GF(2⁸) = F₂[x]/(x⁸+x⁴+x³+x+1) kernels: shift-and-add with masks, SWAR, and bit-slicing.
pub mod gf256 {
    use super::opaque;

    /// The reduction polynomial x⁸+x⁴+x³+x+1.
    pub const POLY: u32 = 0x11B;

    /// All-ones if bit `i` of `x` is set, else zero (`SBFX`, or `LSL` + `ASR`).
    #[inline(always)]
    fn bit_mask(x: u32, i: u32) -> u32 {
        opaque((((x << (31 - i)) as i32) >> 31) as u32)
    }

    /// `x · v mod POLY` for `v < 256` (branch-free).
    #[inline(always)]
    pub fn xtime(v: u32) -> u32 {
        ((v << 1) ^ (0x1B & opaque(0u32.wrapping_sub(v >> 7)))) & 0xFF
    }

    /// Carry-less 8×8 → 15-bit product: for each bit i of `b`, `r ^= (a << i) & mask_i`
    /// (mask, then `AND` with a shifted operand, then `EOR`: three instructions per bit).
    #[inline(always)]
    pub fn clmul(a: u8, b: u8) -> u32 {
        let (a, b) = (a as u32, b as u32);
        let mut r = 0u32;
        for i in 0..8 {
            r ^= (a << i) & bit_mask(b, i);
        }
        r
    }

    /// Reduce a polynomial of degree ≤ 14 modulo POLY: two folds of the high byte,
    /// `x ^= h · 0x11B` with `h = x >> 8` (shifts and XORs only).
    #[inline(always)]
    pub fn reduce(x: u32) -> u8 {
        let h = x >> 8;
        let x = x ^ (h << 8) ^ (h << 4) ^ (h << 3) ^ (h << 1) ^ h;
        let h = x >> 8;
        (x ^ (h << 4) ^ (h << 3) ^ (h << 1) ^ h) as u8
    }

    /// One field multiplication (carry-less multiply + reduction, about 35 instructions).
    #[inline(never)]
    pub fn mul(a: u8, b: u8) -> u8 {
        reduce(clmul(a, b))
    }

    /// Variable × variable dot product, one element at a time: XOR the unreduced carry-less
    /// products and reduce once at the end.
    #[inline(never)]
    pub fn dot_clmul(a: &[u8], b: &[u8]) -> u8 {
        assert_eq!(a.len(), b.len());
        let mut acc = 0u32;
        for (&x, &y) in a.iter().zip(b) {
            acc ^= clmul(x, y);
        }
        reduce(acc)
    }

    /// Two carry-less products per 32-bit word: the even and odd bytes of `wa`, `wb` are
    /// spread into 16-bit lanes; a lane of `b` bit i expands to 0xFFFF with `(m << 16) - m`.
    /// Returns the XOR of all four 15-bit products, still in two 16-bit lanes.
    #[inline(always)]
    fn clmul_word16(wa: u32, wb: u32) -> u32 {
        const SPREAD: u32 = 0x00FF_00FF;
        const LANE_BIT: u32 = 0x0001_0001;
        let (ae, ao) = (wa & SPREAD, (wa >> 8) & SPREAD);
        let (be, bo) = (wb & SPREAD, (wb >> 8) & SPREAD);
        let mut r = 0u32;
        let mut i = 0;
        while i < 8 {
            let me = (be >> i) & LANE_BIT;
            let mo = (bo >> i) & LANE_BIT;
            let me = (me << 16).wrapping_sub(me);
            let mo = (mo << 16).wrapping_sub(mo);
            r ^= (me & (ae << i)) ^ (mo & (ao << i));
            i += 1;
        }
        r
    }

    /// Variable × variable dot product, SWAR with two 16-bit lanes per register
    /// (four products per loop iteration), one reduction at the end.
    #[inline(never)]
    pub fn dot_swar16(a: &[u8], b: &[u8]) -> u8 {
        assert_eq!(a.len(), b.len());
        let (ac, at) = a.as_chunks::<4>();
        let (bc, bt) = b.as_chunks::<4>();
        let mut acc = 0u32;
        for (x, y) in ac.iter().zip(bc) {
            acc ^= clmul_word16(u32::from_le_bytes(*x), u32::from_le_bytes(*y));
        }
        if !at.is_empty() {
            let (mut xa, mut xb) = ([0u8; 4], [0u8; 4]);
            xa[..at.len()].copy_from_slice(at);
            xb[..bt.len()].copy_from_slice(bt);
            acc ^= clmul_word16(u32::from_le_bytes(xa), u32::from_le_bytes(xb));
        }
        reduce((acc ^ (acc >> 16)) & 0xFFFF)
    }

    /// SWAPMOVE: exchange the bits of `w[j]` selected by `mask` with the bits of `w[i]` at
    /// `mask << n`.
    #[inline(always)]
    fn swapmove(w: &mut [u32; 8], i: usize, j: usize, mask: u32, n: u32) {
        let t = ((w[i] >> n) ^ w[j]) & mask;
        w[j] ^= t;
        w[i] ^= t << n;
    }

    /// Load 32 bytes and transpose them into 8 bit-planes: afterwards `w[p]` holds bit p of
    /// every byte (an 8×8 bit transpose run on the four byte positions at once).
    #[inline(always)]
    fn planes(x: &[u8; 32]) -> [u32; 8] {
        let (words, _) = x.as_chunks::<4>();
        let mut w = [0u32; 8];
        for (wi, b) in w.iter_mut().zip(words) {
            *wi = u32::from_le_bytes(*b);
        }
        swapmove(&mut w, 0, 1, 0x5555_5555, 1);
        swapmove(&mut w, 2, 3, 0x5555_5555, 1);
        swapmove(&mut w, 4, 5, 0x5555_5555, 1);
        swapmove(&mut w, 6, 7, 0x5555_5555, 1);
        swapmove(&mut w, 0, 2, 0x3333_3333, 2);
        swapmove(&mut w, 1, 3, 0x3333_3333, 2);
        swapmove(&mut w, 4, 6, 0x3333_3333, 2);
        swapmove(&mut w, 5, 7, 0x3333_3333, 2);
        swapmove(&mut w, 0, 4, 0x0F0F_0F0F, 4);
        swapmove(&mut w, 1, 5, 0x0F0F_0F0F, 4);
        swapmove(&mut w, 2, 6, 0x0F0F_0F0F, 4);
        swapmove(&mut w, 3, 7, 0x0F0F_0F0F, 4);
        w
    }

    /// Bit-sliced 4×4 schoolbook product XORed into 7 planes (16 AND + 16 XOR).
    #[inline(always)]
    fn mac4(s: &mut [u32; 7], a: [u32; 4], b: [u32; 4]) {
        for (i, &ai) in a.iter().enumerate() {
            for (j, &bj) in b.iter().enumerate() {
                s[i + j] ^= ai & bj;
            }
        }
    }

    /// One Karatsuba level over the nibbles (a = aL + aH·x⁴): the three 4×4 products are
    /// accumulated separately across blocks and combined once at the end, which the dot
    /// product allows because it is linear.
    #[inline(always)]
    fn bitsliced_mac(s: &mut [[u32; 7]; 3], a: &[u32; 8], b: &[u32; 8]) {
        let (al, ah) = ([a[0], a[1], a[2], a[3]], [a[4], a[5], a[6], a[7]]);
        let (bl, bh) = ([b[0], b[1], b[2], b[3]], [b[4], b[5], b[6], b[7]]);
        let am = [al[0] ^ ah[0], al[1] ^ ah[1], al[2] ^ ah[2], al[3] ^ ah[3]];
        let bm = [bl[0] ^ bh[0], bl[1] ^ bh[1], bl[2] ^ bh[2], bl[3] ^ bh[3]];
        mac4(&mut s[0], al, bl);
        mac4(&mut s[1], am, bm);
        mac4(&mut s[2], ah, bh);
    }

    /// Variable × variable dot product, bit-sliced: 32 products per iteration, one reduction
    /// and eight parities at the end.
    #[inline(never)]
    pub fn dot_bitsliced(a: &[u8], b: &[u8]) -> u8 {
        assert_eq!(a.len(), b.len());
        let (ac, at) = a.as_chunks::<32>();
        let (bc, bt) = b.as_chunks::<32>();
        let mut s = [[0u32; 7]; 3];
        for (x, y) in ac.iter().zip(bc) {
            bitsliced_mac(&mut s, &planes(x), &planes(y));
        }
        if !at.is_empty() {
            let (mut xa, mut xb) = ([0u8; 32], [0u8; 32]);
            xa[..at.len()].copy_from_slice(at);
            xb[..bt.len()].copy_from_slice(bt);
            bitsliced_mac(&mut s, &planes(&xa), &planes(&xb));
        }
        // a·b = P0 + (P1 + P0 + P2)·x⁴ + P2·x⁸
        let mut c = [0u32; 15];
        for k in 0..7 {
            c[k] ^= s[0][k];
            c[k + 4] ^= s[1][k] ^ s[0][k] ^ s[2][k];
            c[k + 8] ^= s[2][k];
        }
        // x^k = x^(k-4) + x^(k-5) + x^(k-7) + x^(k-8) for k >= 8, folded from the top down
        for k in (8..15).rev() {
            let t = c[k];
            c[k - 4] ^= t;
            c[k - 5] ^= t;
            c[k - 7] ^= t;
            c[k - 8] ^= t;
        }
        let mut out = 0u32;
        for (p, &plane) in c[..8].iter().enumerate() {
            let mut x = plane;
            x ^= x >> 16;
            x ^= x >> 8;
            x ^= x >> 4;
            x ^= x >> 2;
            x ^= x >> 1;
            out |= (x & 1) << p;
        }
        out as u8
    }

    /// `c · x^i` for i = 0..7, each replicated into the four bytes of a word.
    #[inline(always)]
    fn coeff_words(c: u8) -> [u32; 8] {
        let mut k = [0u32; 8];
        let mut v = c as u32;
        for ki in k.iter_mut() {
            *ki = v * 0x0101_0101;
            v = xtime(v);
        }
        k
    }

    /// Four products `c · s_q` at once: bit i of every byte of `w` expands to a 0x00/0xFF byte
    /// mask (`(m << 8) - m`), which selects the replicated constant `c · x^i`.
    #[inline(always)]
    fn mul_word(k: &[u32; 8], w: u32) -> u32 {
        let mut acc = 0u32;
        for (i, &ki) in k.iter().enumerate() {
            let m = (w >> i) & 0x0101_0101;
            acc ^= (m << 8).wrapping_sub(m) & ki;
        }
        acc
    }

    /// Scalar × vector `dst[j] ^= c · src[j]`, SWAR with four bytes per register. This is
    /// both the Σ rᵢMᵢ inner loop and the Gauss–Jordan row elimination (subtraction is XOR).
    #[inline(never)]
    pub fn axpy_swar(dst: &mut [u8], c: u8, src: &[u8]) {
        assert_eq!(dst.len(), src.len());
        let k = coeff_words(c);
        let (dc, dt) = dst.as_chunks_mut::<4>();
        let (sc, st) = src.as_chunks::<4>();
        for (d, s) in dc.iter_mut().zip(sc) {
            *d = (u32::from_le_bytes(*d) ^ mul_word(&k, u32::from_le_bytes(*s))).to_le_bytes();
        }
        if !dt.is_empty() {
            let mut sb = [0u8; 4];
            sb[..st.len()].copy_from_slice(st);
            let m = mul_word(&k, u32::from_le_bytes(sb)).to_le_bytes();
            for (d, mb) in dt.iter_mut().zip(m) {
                *d ^= mb;
            }
        }
    }
}

/// The scalar Keccak-f[1600] of the benchmark (`../src/keccak.rs`, as in xof.rs), to put the
/// field kernels next to the cost of generating their inputs with SHAKE.
pub mod sponge {
    include!("../../src/keccak.rs");

    /// One Keccak-f[1600] permutation (24 rounds).
    #[inline(never)]
    pub fn permute(s: &mut [u64; 25]) {
        keccak_f1600(s)
    }
}

#[cfg(test)]
mod tests {
    use super::{f251, gf256};

    fn gf_mul_slow(a: u8, b: u8) -> u8 {
        let (mut a, mut b, mut r) = (a as u32, b, 0u32);
        while b != 0 {
            if b & 1 == 1 {
                r ^= a;
            }
            a <<= 1;
            if a & 0x100 != 0 {
                a ^= gf256::POLY;
            }
            b >>= 1;
        }
        r as u8
    }

    struct Rng(u64);
    impl Rng {
        fn byte(&mut self) -> u8 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 24) as u8
        }
    }

    #[test]
    fn gf_mul_exhaustive() {
        assert_eq!(gf256::mul(0x57, 0x83), 0xC1);
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                assert_eq!(gf256::mul(a, b), gf_mul_slow(a, b));
            }
        }
    }

    #[test]
    fn keccak_zero_state() {
        // Keccak-f[1600] of the all-zero state, first lane (XKCP test vector)
        let mut st = [0u64; 25];
        super::sponge::permute(&mut st);
        assert_eq!(st[0], 0xF125_8F79_40E1_DDE7);
    }

    #[test]
    fn f251_mul_exhaustive() {
        for a in 0..251u32 {
            for b in 0..251u32 {
                assert_eq!(f251::mul(a as u8, b as u8) as u32, a * b % 251);
            }
        }
        for x in [0u32, 1, 250, 251, 65535, 65536, 1 << 31, u32::MAX] {
            assert_eq!(f251::from_u32_fold16(x) as u32, x % 251);
        }
    }

    #[test]
    fn kernels_match_reference() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for len in [0usize, 1, 3, 4, 5, 31, 32, 33, 63, 64, 65, 156, 228, 306] {
            let a: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
            let b: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
            let dexp = a.iter().zip(&b).fold(0u8, |s, (&x, &y)| s ^ gf_mul_slow(x, y));
            assert_eq!(gf256::dot_clmul(&a, &b), dexp);
            assert_eq!(gf256::dot_swar16(&a, &b), dexp);
            assert_eq!(gf256::dot_bitsliced(&a, &b), dexp);
            for c in [0u8, 1, 2, 0x53, 0xCA, 0xFF] {
                let mut d = b.clone();
                gf256::axpy_swar(&mut d, c, &a);
                let e: Vec<u8> = b.iter().zip(&a).map(|(&y, &x)| y ^ gf_mul_slow(c, x)).collect();
                assert_eq!(d, e);
            }
            let a: Vec<u8> = a.iter().map(|&x| x % 251).collect();
            let b: Vec<u8> = b.iter().map(|&x| x % 251).collect();
            let dexp = a.iter().zip(&b).map(|(&x, &y)| x as u64 * y as u64).sum::<u64>() % 251;
            assert_eq!(f251::dot(&a, &b) as u64, dexp);
            let mut acc = vec![7u32; len];
            f251::axpy_u32(&mut acc, 250, &a);
            let mut red = vec![0u8; len];
            f251::reduce_u32(&acc, &mut red);
            for j in 0..len {
                assert_eq!(acc[j], 7 + 250 * a[j] as u32);
                assert_eq!(red[j] as u32, acc[j] % 251);
            }
            let raw: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
            let kept: Vec<u8> = raw.iter().copied().filter(|&x| x < 251).collect();
            let mut out = vec![0u8; kept.len()];
            assert_eq!(f251::reject_public(&raw, &mut out), kept.len());
            assert_eq!(out, kept);
            let mut d = b.clone();
            f251::row_elim(&mut d, 77, &a);
            for j in 0..len {
                assert_eq!(d[j] as u32, (b[j] as u32 + 251 * 77 - 77 * a[j] as u32) % 251);
            }
        }
    }
}
