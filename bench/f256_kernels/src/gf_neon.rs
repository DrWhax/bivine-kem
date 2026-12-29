//! aarch64 NEON backend of `gf::GfOps`: two 16-entry nibble tables per multiplier (built with
//! one PMULL pair, as in `aarch64.rs`), `vqtbl1q_u8` products, and PMULL dot products.
//!
//! `Neon<true>` uses PMULL dot products where the F_251 code uses dot products. `Neon<false>`
//! restructures them into scalar x vector form exactly as the x86 PSHUFB backend must (no
//! cheap variable x variable product), so the Mac can time the x86-without-GFNI schedule.

use core::arch::aarch64::*;

use crate::gf::{GfOps, mul_ct};

pub struct Neon<const VV: bool>;

/// Reduction tables: the high-byte nibble h contributes (h * x^8) mod p and (h * x^12) mod p.
const fn red_tables() -> ([u8; 16], [u8; 16]) {
    let mut t1 = [0u8; 16];
    let mut t2 = [0u8; 16];
    let mut k = 0;
    while k < 16 {
        let mut a = (k as u32) << 8;
        let mut b = (k as u32) << 12;
        let mut i = 15;
        while i >= 8 {
            if (a >> i) & 1 == 1 {
                a ^= 0x11B << (i - 8);
            }
            if (b >> i) & 1 == 1 {
                b ^= 0x11B << (i - 8);
            }
            i -= 1;
        }
        t1[k] = a as u8;
        t2[k] = b as u8;
        k += 1;
    }
    (t1, t2)
}
const RED: ([u8; 16], [u8; 16]) = red_tables();
const IDX: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Reduce 16 unreduced carry-less products (two u16x8) to 16 field bytes.
#[inline(always)]
unsafe fn reduce16(p_lo: uint16x8_t, p_hi: uint16x8_t) -> uint8x16_t {
    unsafe {
        let t1 = vld1q_u8(RED.0.as_ptr());
        let t2 = vld1q_u8(RED.1.as_ptr());
        let b0 = vreinterpretq_u8_u16(p_lo);
        let b1 = vreinterpretq_u8_u16(p_hi);
        let lo = vuzp1q_u8(b0, b1);
        let hi = vuzp2q_u8(b0, b1);
        let r = veorq_u8(vqtbl1q_u8(t1, vandq_u8(hi, vdupq_n_u8(0x0F))), vqtbl1q_u8(t2, vshrq_n_u8::<4>(hi)));
        veorq_u8(lo, r)
    }
}

#[inline(always)]
unsafe fn mul16(s: uint8x16_t, t: uint8x16x2_t) -> uint8x16_t {
    unsafe { veorq_u8(vqtbl1q_u8(t.0, vandq_u8(s, vdupq_n_u8(0x0F))), vqtbl1q_u8(t.1, vshrq_n_u8::<4>(s))) }
}

#[inline(always)]
unsafe fn ld(p: *const u8) -> uint8x16_t {
    unsafe { vld1q_u8(p) }
}

#[inline(always)]
unsafe fn st(p: *mut u8, v: uint8x16_t) {
    unsafe { vst1q_u8(p, v) }
}

/// The multiplier held in a table pair (`lo[1] = c`), for the scalar short-slice path.
#[inline(always)]
unsafe fn tab_scalar(t: uint8x16x2_t) -> u8 {
    unsafe { vgetq_lane_u8::<1>(t.0) }
}

/// 16 x 16 byte transpose: `trn1/trn2` on bytes, halfwords and words, then 64-bit zips.
#[inline(always)]
unsafe fn tile16(src: *const u8, ss: usize, dst: *mut u8, ds: usize) {
    unsafe {
        let r: [uint8x16_t; 16] = core::array::from_fn(|i| ld(src.add(i * ss)));
        // stage 1: S[i] u16[k] = column 2k (i even) / 2k+1 (i odd) of rows (i & !1), +1
        let mut s1 = [vdupq_n_u8(0); 16];
        for i in (0..16).step_by(2) {
            s1[i] = vtrn1q_u8(r[i], r[i + 1]);
            s1[i + 1] = vtrn2q_u8(r[i], r[i + 1]);
        }
        // stage 2: T[b+q] u32[k] = column 4k+q of rows b..b+4
        let mut s2 = [vdupq_n_u8(0); 16];
        for b in (0..16).step_by(4) {
            for q in 0..2 {
                let (x, y) = (vreinterpretq_u16_u8(s1[b + q]), vreinterpretq_u16_u8(s1[b + q + 2]));
                s2[b + q] = vreinterpretq_u8_u16(vtrn1q_u16(x, y));
                s2[b + q + 2] = vreinterpretq_u8_u16(vtrn2q_u16(x, y));
            }
        }
        // stage 3: U[B+i] u64[k] = column 8k+i of rows B..B+8
        let mut s3 = [vdupq_n_u8(0); 16];
        for bb in [0usize, 8] {
            for q in 0..4 {
                let (x, y) = (vreinterpretq_u32_u8(s2[bb + q]), vreinterpretq_u32_u8(s2[bb + q + 4]));
                s3[bb + q] = vreinterpretq_u8_u32(vtrn1q_u32(x, y));
                s3[bb + q + 4] = vreinterpretq_u8_u32(vtrn2q_u32(x, y));
            }
        }
        // stage 4: column i = rows 0..8 from U[i], rows 8..16 from U[8+i]
        for i in 0..8 {
            let (x, y) = (vreinterpretq_u64_u8(s3[i]), vreinterpretq_u64_u8(s3[8 + i]));
            st(dst.add(i * ds), vreinterpretq_u8_u64(vzip1q_u64(x, y)));
            st(dst.add((8 + i) * ds), vreinterpretq_u8_u64(vzip2q_u64(x, y)));
        }
    }
}

/// One 16-byte step of `dot3`: unreduced carry-less products of `va & mask` with the three
/// rows at `off`, XORed into the accumulators.
#[inline(always)]
unsafe fn dot3_step(acc: &mut [[uint16x8_t; 2]; 3], va: uint8x16_t, bs: &[*const u8; 3], off: usize, mask: uint8x16_t) {
    unsafe {
        let pa = vreinterpretq_p8_u8(vandq_u8(va, mask));
        for k in 0..3 {
            let vb = vreinterpretq_p8_u8(ld(bs[k].add(off)));
            acc[k][0] = veorq_u16(acc[k][0], vreinterpretq_u16_p16(vmull_p8(vget_low_p8(pa), vget_low_p8(vb))));
            acc[k][1] = veorq_u16(acc[k][1], vreinterpretq_u16_p16(vmull_high_p8(pa, vb)));
        }
    }
}

impl<const VV: bool> GfOps for Neon<VV> {
    const NAME: &'static str = if VV { "NEON TBL + PMULL dot" } else { "NEON TBL, x86-style (no var x var)" };
    const NATIVE_VV: bool = VV;
    type Tab = uint8x16x2_t;

    #[inline(always)]
    unsafe fn tab(c: u8) -> uint8x16x2_t {
        unsafe {
            let k = vld1q_u8(IDX.as_ptr());
            let kh = vshlq_n_u8::<4>(k);
            let pc = vreinterpretq_p8_u8(vdupq_n_u8(c));
            let lo = reduce16(
                vreinterpretq_u16_p16(vmull_p8(vreinterpret_p8_u8(vget_low_u8(k)), vget_low_p8(pc))),
                vreinterpretq_u16_p16(vmull_high_p8(vreinterpretq_p8_u8(k), pc)),
            );
            let hi = reduce16(
                vreinterpretq_u16_p16(vmull_p8(vreinterpret_p8_u8(vget_low_u8(kh)), vget_low_p8(pc))),
                vreinterpretq_u16_p16(vmull_high_p8(vreinterpretq_p8_u8(kh), pc)),
            );
            uint8x16x2_t(lo, hi)
        }
    }

    #[inline(always)]
    unsafe fn madd(dst: &mut [u8], t: uint8x16x2_t, src: &[u8]) {
        let len = dst.len();
        assert_eq!(len, src.len());
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        unsafe {
            if len < 16 {
                let c = tab_scalar(t);
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d ^= mul_ct(c, s);
                }
                return;
            }
            // last (possibly overlapping) vector from the original dst, stored after the loop
            let last = len - 16;
            let rl = veorq_u8(ld(dp.add(last)), mul16(ld(sp.add(last)), t));
            let mut i = 0;
            while i + 32 <= len {
                let m0 = mul16(ld(sp.add(i)), t);
                let m1 = mul16(ld(sp.add(i + 16)), t);
                st(dp.add(i), veorq_u8(ld(dp.add(i)), m0));
                st(dp.add(i + 16), veorq_u8(ld(dp.add(i + 16)), m1));
                i += 32;
            }
            if i + 16 <= len {
                st(dp.add(i), veorq_u8(ld(dp.add(i)), mul16(ld(sp.add(i)), t)));
            }
            st(dp.add(last), rl);
        }
    }

    #[inline(always)]
    unsafe fn madd3(d0: &mut [u8], d1: &mut [u8], d2: &mut [u8], t: [uint8x16x2_t; 3], src: &[u8]) {
        let len = src.len();
        assert!(d0.len() == len && d1.len() == len && d2.len() == len);
        unsafe {
            if len < 16 {
                Self::madd(d0, t[0], src);
                Self::madd(d1, t[1], src);
                Self::madd(d2, t[2], src);
                return;
            }
            let (p0, p1, p2, sp) = (d0.as_mut_ptr(), d1.as_mut_ptr(), d2.as_mut_ptr(), src.as_ptr());
            let m = vdupq_n_u8(0x0F);
            let prod = |tt: uint8x16x2_t, lo: uint8x16_t, hi: uint8x16_t| veorq_u8(vqtbl1q_u8(tt.0, lo), vqtbl1q_u8(tt.1, hi));
            let last = len - 16;
            let sl = ld(sp.add(last));
            let (ll, hl) = (vandq_u8(sl, m), vshrq_n_u8::<4>(sl));
            let r0 = veorq_u8(ld(p0.add(last)), prod(t[0], ll, hl));
            let r1 = veorq_u8(ld(p1.add(last)), prod(t[1], ll, hl));
            let r2 = veorq_u8(ld(p2.add(last)), prod(t[2], ll, hl));
            let mut i = 0;
            while i + 16 <= len {
                let s = ld(sp.add(i));
                let (lo, hi) = (vandq_u8(s, m), vshrq_n_u8::<4>(s));
                st(p0.add(i), veorq_u8(ld(p0.add(i)), prod(t[0], lo, hi)));
                st(p1.add(i), veorq_u8(ld(p1.add(i)), prod(t[1], lo, hi)));
                st(p2.add(i), veorq_u8(ld(p2.add(i)), prod(t[2], lo, hi)));
                i += 16;
            }
            st(p0.add(last), r0);
            st(p1.add(last), r1);
            st(p2.add(last), r2);
        }
    }

    #[inline(always)]
    unsafe fn mul(dst: &mut [u8], t: uint8x16x2_t, src: &[u8]) {
        let len = dst.len();
        assert_eq!(len, src.len());
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        unsafe {
            if len < 16 {
                let c = tab_scalar(t);
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = mul_ct(c, s);
                }
                return;
            }
            let mut i = 0;
            while i + 16 <= len {
                st(dp.add(i), mul16(ld(sp.add(i)), t));
                i += 16;
            }
            st(dp.add(len - 16), mul16(ld(sp.add(len - 16)), t));
        }
    }

    #[inline(always)]
    unsafe fn dot3(a: &[u8], b0: &[u8], b1: &[u8], b2: &[u8]) -> [u8; 3] {
        let len = a.len();
        assert!(b0.len() == len && b1.len() == len && b2.len() == len);
        if len < 16 {
            let mut r = [0u8; 3];
            for j in 0..len {
                r[0] ^= mul_ct(a[j], b0[j]);
                r[1] ^= mul_ct(a[j], b1[j]);
                r[2] ^= mul_ct(a[j], b2[j]);
            }
            return r;
        }
        unsafe {
            let z = vdupq_n_u16(0);
            let mut acc = [[z; 2]; 3];
            let bs = [b0.as_ptr(), b1.as_ptr(), b2.as_ptr()];
            let all = vdupq_n_u8(0xFF);
            let mut i = 0;
            while i + 16 <= len {
                dot3_step(&mut acc, ld(a.as_ptr().add(i)), &bs, i, all);
                i += 16;
            }
            if i < len {
                // overlapping last vector, lanes already counted masked off
                let off = len - 16;
                let keep = vcgeq_u8(vld1q_u8(IDX.as_ptr()), vdupq_n_u8((i - off) as u8));
                dot3_step(&mut acc, ld(a.as_ptr().add(off)), &bs, off, keep);
            }
            let mut r = [0u8; 3];
            for k in 0..3 {
                let v = reduce16(acc[k][0], acc[k][1]);
                let w = vget_lane_u64::<0>(vreinterpret_u64_u8(veor_u8(vget_low_u8(v), vget_high_u8(v))));
                let w = w ^ (w >> 32);
                let w = w ^ (w >> 16);
                r[k] = (w ^ (w >> 8)) as u8;
            }
            r
        }
    }

    #[inline(always)]
    unsafe fn transpose(src: &[u8], rows: usize, cols: usize, ss: usize, dst: &mut [u8], ds: usize) {
        unsafe { crate::gf::transpose_tiled(src, rows, cols, ss, dst, ds, |s, ss, d, ds| tile16(s, ss, d, ds)) }
    }

    #[inline(always)]
    unsafe fn and_or(a: &[u8], m: &[u8]) -> u8 {
        let len = a.len();
        debug_assert!(len % 16 == 0 && m.len() >= len);
        unsafe {
            let mut acc = vdupq_n_u8(0);
            let mut i = 0;
            while i + 16 <= len {
                acc = vorrq_u8(acc, vandq_u8(ld(a.as_ptr().add(i)), ld(m.as_ptr().add(i))));
                i += 16;
            }
            let w = vget_lane_u64::<0>(vreinterpret_u64_u8(vorr_u8(vget_low_u8(acc), vget_high_u8(acc))));
            let w = w | (w >> 32);
            let w = w | (w >> 16);
            (w | (w >> 8)) as u8
        }
    }
}
