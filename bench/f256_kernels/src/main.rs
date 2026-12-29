//! Micro-benchmark: F_251 (current BiVine kernels) vs GF(2^8) = F_2[x]/(x^8+x^4+x^3+x+1)
//! on aarch64 NEON. Standalone crate with no dependencies; it does not link `bivine-kem`.
//! It produced the kernel tables of `analysis/f256_evaluation.md`. Run it with
//! `cargo run --release` in `bench/f256_kernels` (aarch64 only).
//!
//! Kernels:
//!   F251  axpy_u32      : dst_u32[j] += c * src[j]          (copy of simd.rs NEON kernel; lazy)
//!   F251  reduce_u32    : u32 -> u8 Barrett (copy of field.rs from_u32_barrett64), scalar as in kem.rs
//!   F251  row_elim      : dst[j] = dst[j] - f*piv[j] mod 251 (copy of simd.rs NEON, u16 Barrett)
//!   F251  dot           : sum a[j]*b[j] mod 251 (copy of simd.rs NEON)
//!   GF256 axpy_tbl      : dst_u8[j] ^= c * src[j]   via two 16-entry nibble tables (vqtbl1q_u8)
//!   GF256 axpy_pmull_lazy: dst_u16[j] ^= clmul(c, src[j]) (vmull_p8), reduce once at the end
//!   GF256 axpy_pmull_red : dst_u8[j] ^= c*src[j], PMULL + immediate reduction (nibble-table reduce)
//!   GF256 dot_pmull     : xor_j clmul(a[j], b[j]) then one reduction
//! Plus the encaps-shaped kernel C = sum_{i<K} r_i M_i with pre-expanded M_i (single thread).

#[cfg(not(target_arch = "aarch64"))]
compile_error!("f256_kernels uses NEON intrinsics and builds only on aarch64");

use core::arch::aarch64::*;
#[allow(dead_code)]
mod keccak {
    include!("keccak.rs");
    pub fn perm(s: &mut [u64; 25]) { keccak_f1600(s) }
}
use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------- scalar references
const POLY: u16 = 0x11B;

#[inline]
fn gf_mul_ref(a: u8, b: u8) -> u8 {
    // constant-time shift-and-xor (reference only)
    let mut r: u16 = 0;
    let a = a as u16;
    for i in 0..8 {
        let bit = ((b >> i) & 1) as u16;
        r ^= (a << i) & 0u16.wrapping_sub(bit);
    }
    for i in (8..15).rev() {
        let bit = (r >> i) & 1;
        r ^= (POLY << (i - 8)) & 0u16.wrapping_sub(bit);
    }
    r as u8
}

#[inline]
fn f251_from_u32(x: u32) -> u8 {
    let q = ((x as u64) * 17_111_423u64) >> 32;
    let mut r = (x as u64) - q * 251;
    // two constant-time conditional subtractions
    for _ in 0..2 {
        let d = r.wrapping_sub(251);
        let m = 0u64.wrapping_sub(d >> 63);
        r = d.wrapping_add(251 & m);
    }
    r as u8
}

// ---------------------------------------------------------------- F_251 NEON (copied logic)
#[inline(always)]
unsafe fn barrett_u16x8_mod251(s: uint16x8_t) -> uint16x8_t {
    unsafe {
        let v261 = vdup_n_u16(261);
        let v251 = vdupq_n_u16(251);
        let lo32 = vmull_u16(vget_low_u16(s), v261);
        let hi32 = vmull_u16(vget_high_u16(s), v261);
        let q = vcombine_u16(vshrn_n_u32::<16>(lo32), vshrn_n_u32::<16>(hi32));
        let r = vmlsq_u16(s, q, v251);
        let cmp = vcgeq_u16(r, v251);
        vsubq_u16(r, vandq_u16(cmp, v251))
    }
}

#[inline(always)]
fn f251_axpy_u32(dst: &mut [u32], coeff: u8, src: &[u8]) {
    let len = dst.len();
    assert_eq!(len, src.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0;
    unsafe {
        let vc_lo = vdup_n_u8(coeff);
        let vc_q = vdupq_n_u8(coeff);
        while i + 16 <= len {
            let vs = vld1q_u8(sp.add(i));
            let p_lo = vmull_u8(vget_low_u8(vs), vc_lo);
            let p_hi = vmull_high_u8(vs, vc_q);
            let d0 = vld1q_u32(dp.add(i));
            let d1 = vld1q_u32(dp.add(i + 4));
            let d2 = vld1q_u32(dp.add(i + 8));
            let d3 = vld1q_u32(dp.add(i + 12));
            vst1q_u32(dp.add(i), vaddw_u16(d0, vget_low_u16(p_lo)));
            vst1q_u32(dp.add(i + 4), vaddw_high_u16(d1, p_lo));
            vst1q_u32(dp.add(i + 8), vaddw_u16(d2, vget_low_u16(p_hi)));
            vst1q_u32(dp.add(i + 12), vaddw_high_u16(d3, p_hi));
            i += 16;
        }
    }
    let c = coeff as u32;
    while i < len {
        dst[i] += c * src[i] as u32;
        i += 1;
    }
}

/// Final reduction as done in kem.rs: `acc.iter().map(|&x| Fp::from_u32(x))`.
#[inline(never)]
fn f251_reduce_u32_scalar(acc: &[u32], out: &mut [u8]) {
    for (o, &a) in out.iter_mut().zip(acc.iter()) {
        *o = f251_from_u32(a);
    }
}

#[inline(always)]
fn f251_row_elim(dst: &mut [u8], neg_f: u8, piv: &[u8]) {
    let len = dst.len();
    let dp = dst.as_mut_ptr();
    let pp = piv.as_ptr();
    let mut i = 0;
    unsafe {
        let vf_lo = vdup_n_u8(neg_f);
        let vf_q = vdupq_n_u8(neg_f);
        while i + 16 <= len {
            let vd = vld1q_u8(dp.add(i));
            let vp = vld1q_u8(pp.add(i));
            let s_lo = vmlal_u8(vmovl_u8(vget_low_u8(vd)), vget_low_u8(vp), vf_lo);
            let s_hi = vmlal_high_u8(vmovl_high_u8(vd), vp, vf_q);
            let r_lo = barrett_u16x8_mod251(s_lo);
            let r_hi = barrett_u16x8_mod251(s_hi);
            vst1q_u8(dp.add(i), vcombine_u8(vmovn_u16(r_lo), vmovn_u16(r_hi)));
            i += 16;
        }
    }
    while i < len {
        dst[i] = ((dst[i] as u32 + neg_f as u32 * piv[i] as u32) % 251) as u8;
        i += 1;
    }
}

#[inline(always)]
fn f251_dot(a: &[u8], b: &[u8]) -> u8 {
    let len = a.len();
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    let mut acc: u32 = unsafe {
        let mut v0 = vdupq_n_u32(0);
        let mut v1 = vdupq_n_u32(0);
        while i + 16 <= len {
            let va = vld1q_u8(ap.add(i));
            let vb = vld1q_u8(bp.add(i));
            v0 = vpadalq_u16(v0, vmull_u8(vget_low_u8(va), vget_low_u8(vb)));
            v1 = vpadalq_u16(v1, vmull_high_u8(va, vb));
            i += 16;
        }
        vaddvq_u32(vaddq_u32(v0, v1))
    };
    while i < len {
        acc += a[i] as u32 * b[i] as u32;
        i += 1;
    }
    f251_from_u32(acc)
}

// ---------------------------------------------------------------- GF(2^8) NEON
/// Reduction tables: hi-byte nibble h contributes (h * x^8) mod p and (h * x^12) mod p.
const fn red_tables() -> ([u8; 16], [u8; 16]) {
    let mut t1 = [0u8; 16];
    let mut t2 = [0u8; 16];
    let mut k = 0;
    while k < 16 {
        // reduce k * x^8 and k * x^12 (polynomial, degree <= 15)
        let mut a = (k as u32) << 8;
        let mut b = (k as u32) << 12;
        let mut i = 15;
        while i >= 8 {
            if (a >> i) & 1 == 1 {
                a ^= (POLY as u32) << (i - 8);
            }
            if (b >> i) & 1 == 1 {
                b ^= (POLY as u32) << (i - 8);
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

/// Reduce 16 unreduced carry-less products (as two u16x8) to 16 field bytes. Constant time.
#[inline(always)]
unsafe fn gf_reduce16(p_lo: uint16x8_t, p_hi: uint16x8_t, t1: uint8x16_t, t2: uint8x16_t) -> uint8x16_t {
    unsafe {
        let b0 = vreinterpretq_u8_u16(p_lo);
        let b1 = vreinterpretq_u8_u16(p_hi);
        let lo = vuzp1q_u8(b0, b1); // low bytes
        let hi = vuzp2q_u8(b0, b1); // high bytes (degree <= 6 for single products, <= 7 for xor-sums)
        let mask = vdupq_n_u8(0x0F);
        let r = veorq_u8(vqtbl1q_u8(t1, vandq_u8(hi, mask)), vqtbl1q_u8(t2, vshrq_n_u8::<4>(hi)));
        veorq_u8(lo, r)
    }
}

/// Constant-time nibble tables for multiplication by `c`: tlo[k] = c*k, thi[k] = c*(k<<4).
/// Built with one PMULL pair + reduction (no secret-indexed memory access).
#[inline(always)]
unsafe fn gf_nibble_tables(c: u8, t1: uint8x16_t, t2: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
    unsafe {
        const IDX: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let k = vld1q_u8(IDX.as_ptr());
        let kh = vshlq_n_u8::<4>(k);
        let vc = vdupq_n_u8(c);
        let pc = vreinterpretq_p8_u8(vc);
        let lo = gf_reduce16(
            vreinterpretq_u16_p16(vmull_p8(vreinterpret_p8_u8(vget_low_u8(k)), vget_low_p8(pc))),
            vreinterpretq_u16_p16(vmull_high_p8(vreinterpretq_p8_u8(k), pc)),
            t1,
            t2,
        );
        let hi = gf_reduce16(
            vreinterpretq_u16_p16(vmull_p8(vreinterpret_p8_u8(vget_low_u8(kh)), vget_low_p8(pc))),
            vreinterpretq_u16_p16(vmull_high_p8(vreinterpretq_p8_u8(kh), pc)),
            t1,
            t2,
        );
        (lo, hi)
    }
}

#[inline(always)]
fn gf_axpy_tbl(dst: &mut [u8], coeff: u8, src: &[u8]) {
    let len = dst.len();
    assert_eq!(len, src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0;
    unsafe {
        let t1 = vld1q_u8(RED.0.as_ptr());
        let t2 = vld1q_u8(RED.1.as_ptr());
        let (tl, th) = gf_nibble_tables(coeff, t1, t2);
        let mask = vdupq_n_u8(0x0F);
        while i + 32 <= len {
            let s0 = vld1q_u8(sp.add(i));
            let s1 = vld1q_u8(sp.add(i + 16));
            let m0 = veorq_u8(vqtbl1q_u8(tl, vandq_u8(s0, mask)), vqtbl1q_u8(th, vshrq_n_u8::<4>(s0)));
            let m1 = veorq_u8(vqtbl1q_u8(tl, vandq_u8(s1, mask)), vqtbl1q_u8(th, vshrq_n_u8::<4>(s1)));
            vst1q_u8(dp.add(i), veorq_u8(vld1q_u8(dp.add(i)), m0));
            vst1q_u8(dp.add(i + 16), veorq_u8(vld1q_u8(dp.add(i + 16)), m1));
            i += 32;
        }
        while i + 16 <= len {
            let s0 = vld1q_u8(sp.add(i));
            let m0 = veorq_u8(vqtbl1q_u8(tl, vandq_u8(s0, mask)), vqtbl1q_u8(th, vshrq_n_u8::<4>(s0)));
            vst1q_u8(dp.add(i), veorq_u8(vld1q_u8(dp.add(i)), m0));
            i += 16;
        }
        if i < len {
            // zero-padded vector tail (constant time, no scalar field multiply)
            let rem = len - i;
            let mut sb = [0u8; 16];
            sb[..rem].copy_from_slice(&src[i..]);
            let s0 = vld1q_u8(sb.as_ptr());
            let m0 = veorq_u8(vqtbl1q_u8(tl, vandq_u8(s0, mask)), vqtbl1q_u8(th, vshrq_n_u8::<4>(s0)));
            let mut mb = [0u8; 16];
            vst1q_u8(mb.as_mut_ptr(), m0);
            for j in 0..rem {
                dst[i + j] ^= mb[j];
            }
        }
    }
}

/// Lazy: dst16[j] ^= clmul(c, src[j]); reduce later with gf_reduce_u16.
#[inline(always)]
fn gf_axpy_pmull_lazy(dst: &mut [u16], coeff: u8, src: &[u8]) {
    let len = dst.len();
    assert_eq!(len, src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0;
    unsafe {
        let pc = vreinterpretq_p8_u8(vdupq_n_u8(coeff));
        let pcl = vget_low_p8(pc);
        while i + 16 <= len {
            let s = vreinterpretq_p8_u8(vld1q_u8(sp.add(i)));
            let p0 = vreinterpretq_u16_p16(vmull_p8(vget_low_p8(s), pcl));
            let p1 = vreinterpretq_u16_p16(vmull_high_p8(s, pc));
            vst1q_u16(dp.add(i), veorq_u16(vld1q_u16(dp.add(i)), p0));
            vst1q_u16(dp.add(i + 8), veorq_u16(vld1q_u16(dp.add(i + 8)), p1));
            i += 16;
        }
        if i < len {
            let rem = len - i;
            let mut sb = [0u8; 16];
            sb[..rem].copy_from_slice(&src[i..]);
            let s = vreinterpretq_p8_u8(vld1q_u8(sb.as_ptr()));
            let mut pb = [0u16; 16];
            vst1q_u16(pb.as_mut_ptr(), vreinterpretq_u16_p16(vmull_p8(vget_low_p8(s), pcl)));
            vst1q_u16(pb.as_mut_ptr().add(8), vreinterpretq_u16_p16(vmull_high_p8(s, pc)));
            for j in 0..rem {
                dst[i + j] ^= pb[j];
            }
            i = len;
        }
    }
    while i < len {
        let mut r: u16 = 0;
        for b in 0..8 {
            if (src[i] >> b) & 1 == 1 {
                r ^= (coeff as u16) << b;
            }
        }
        dst[i] ^= r;
        i += 1;
    }
}

#[inline(never)]
fn gf_reduce_u16(acc: &[u16], out: &mut [u8]) {
    let len = acc.len();
    let mut i = 0;
    unsafe {
        let t1 = vld1q_u8(RED.0.as_ptr());
        let t2 = vld1q_u8(RED.1.as_ptr());
        while i + 16 <= len {
            let r = gf_reduce16(vld1q_u16(acc.as_ptr().add(i)), vld1q_u16(acc.as_ptr().add(i + 8)), t1, t2);
            vst1q_u8(out.as_mut_ptr().add(i), r);
            i += 16;
        }
    }
    while i < len {
        let mut r = acc[i] as u32;
        for b in (8..16).rev() {
            if (r >> b) & 1 == 1 {
                r ^= (POLY as u32) << (b - 8);
            }
        }
        out[i] = r as u8;
        i += 1;
    }
}

#[inline(always)]
fn gf_axpy_pmull_red(dst: &mut [u8], coeff: u8, src: &[u8]) {
    let len = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0;
    unsafe {
        let t1 = vld1q_u8(RED.0.as_ptr());
        let t2 = vld1q_u8(RED.1.as_ptr());
        let pc = vreinterpretq_p8_u8(vdupq_n_u8(coeff));
        let pcl = vget_low_p8(pc);
        while i + 16 <= len {
            let s = vreinterpretq_p8_u8(vld1q_u8(sp.add(i)));
            let p0 = vreinterpretq_u16_p16(vmull_p8(vget_low_p8(s), pcl));
            let p1 = vreinterpretq_u16_p16(vmull_high_p8(s, pc));
            let r = gf_reduce16(p0, p1, t1, t2);
            vst1q_u8(dp.add(i), veorq_u8(vld1q_u8(dp.add(i)), r));
            i += 16;
        }
        if i < len {
            let rem = len - i;
            let mut sb = [0u8; 16];
            sb[..rem].copy_from_slice(&src[i..]);
            let s = vreinterpretq_p8_u8(vld1q_u8(sb.as_ptr()));
            let p0 = vreinterpretq_u16_p16(vmull_p8(vget_low_p8(s), pcl));
            let p1 = vreinterpretq_u16_p16(vmull_high_p8(s, pc));
            let mut mb = [0u8; 16];
            vst1q_u8(mb.as_mut_ptr(), gf_reduce16(p0, p1, t1, t2));
            for j in 0..rem {
                dst[i + j] ^= mb[j];
            }
        }
    }
}

#[inline(always)]
fn gf_dot_pmull(a: &[u8], b: &[u8]) -> u8 {
    let len = a.len();
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    let mut out = [0u8; 16];
    unsafe {
        let mut x0 = vdupq_n_u16(0);
        let mut x1 = vdupq_n_u16(0);
        while i + 16 <= len {
            let va = vreinterpretq_p8_u8(vld1q_u8(ap.add(i)));
            let vb = vreinterpretq_p8_u8(vld1q_u8(bp.add(i)));
            x0 = veorq_u16(x0, vreinterpretq_u16_p16(vmull_p8(vget_low_p8(va), vget_low_p8(vb))));
            x1 = veorq_u16(x1, vreinterpretq_u16_p16(vmull_high_p8(va, vb)));
            i += 16;
        }
        if i < len {
            let rem = len - i;
            let mut sa = [0u8; 16];
            let mut sb = [0u8; 16];
            sa[..rem].copy_from_slice(&a[i..]);
            sb[..rem].copy_from_slice(&b[i..]);
            let va = vreinterpretq_p8_u8(vld1q_u8(sa.as_ptr()));
            let vb = vreinterpretq_p8_u8(vld1q_u8(sb.as_ptr()));
            x0 = veorq_u16(x0, vreinterpretq_u16_p16(vmull_p8(vget_low_p8(va), vget_low_p8(vb))));
            x1 = veorq_u16(x1, vreinterpretq_u16_p16(vmull_high_p8(va, vb)));
            i = len;
        }
        let t1 = vld1q_u8(RED.0.as_ptr());
        let t2 = vld1q_u8(RED.1.as_ptr());
        vst1q_u8(out.as_mut_ptr(), gf_reduce16(x0, x1, t1, t2));
    }
    let mut acc = out.iter().fold(0u8, |s, &x| s ^ x);
    while i < len {
        acc ^= gf_mul_ref(a[i], b[i]);
        i += 1;
    }
    acc
}

// ---------------------------------------------------------------- helpers
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 56) as u8
    }
    fn f251(&mut self) -> u8 {
        loop {
            let b = self.byte();
            if b < 251 {
                return b;
            }
        }
    }
}

fn bench<F: FnMut()>(mut f: F, _min_ms: f64) -> f64 {
    // calibrate to ~4 ms per sample, then best of 40 samples (robust to background load)
    let mut iters = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        if t.elapsed().as_secs_f64() * 1e3 > 4.0 {
            break;
        }
        iters *= 2;
    }
    let mut best = f64::MAX;
    for _ in 0..40 {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e9 / iters as f64);
    }
    best
}

fn self_test() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    // field mul sanity (AES test vector: 0x57 * 0x83 = 0xC1)
    assert_eq!(gf_mul_ref(0x57, 0x83), 0xC1);
    for len in [1usize, 15, 16, 17, 31, 32, 33, 156, 228, 306] {
        let src: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
        let d0: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
        for c in [0u8, 1, 2, 0x53, 0xCA, 0xFF] {
            let expect: Vec<u8> = d0.iter().zip(&src).map(|(&d, &s)| d ^ gf_mul_ref(c, s)).collect();
            let mut a = d0.clone();
            gf_axpy_tbl(&mut a, c, &src);
            assert_eq!(a, expect, "tbl len {len} c {c}");
            let mut b = d0.clone();
            gf_axpy_pmull_red(&mut b, c, &src);
            assert_eq!(b, expect, "pmull_red len {len} c {c}");
            let mut acc = vec![0u16; len];
            gf_axpy_pmull_lazy(&mut acc, c, &src);
            let mut red = vec![0u8; len];
            gf_reduce_u16(&acc, &mut red);
            let e2: Vec<u8> = src.iter().map(|&s| gf_mul_ref(c, s)).collect();
            assert_eq!(red, e2, "lazy len {len} c {c}");
        }
        let b2: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
        let dexp = src.iter().zip(&b2).fold(0u8, |s, (&x, &y)| s ^ gf_mul_ref(x, y));
        assert_eq!(gf_dot_pmull(&src, &b2), dexp);
        // F251
        let a251: Vec<u8> = (0..len).map(|_| rng.f251()).collect();
        let b251: Vec<u8> = (0..len).map(|_| rng.f251()).collect();
        let dexp = (a251.iter().zip(&b251).map(|(&x, &y)| x as u64 * y as u64).sum::<u64>() % 251) as u8;
        assert_eq!(f251_dot(&a251, &b251), dexp);
        let mut acc = vec![0u32; len];
        f251_axpy_u32(&mut acc, 250, &a251);
        for j in 0..len {
            assert_eq!(acc[j], 250 * a251[j] as u32);
        }
        let mut d = b251.clone();
        f251_row_elim(&mut d, 77, &a251);
        for j in 0..len {
            assert_eq!(d[j] as u32, (b251[j] as u32 + 77 * a251[j] as u32) % 251);
        }
    }
    // lazy xor-accumulation of many products then a single reduction (encaps pattern)
    let len = 156;
    let mut acc = vec![0u16; len];
    let mut expect = vec![0u8; len];
    for _ in 0..101 {
        let c = rng.byte();
        let src: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
        gf_axpy_pmull_lazy(&mut acc, c, &src);
        for j in 0..len {
            expect[j] ^= gf_mul_ref(c, src[j]);
        }
    }
    let mut red = vec![0u8; len];
    gf_reduce_u16(&acc, &mut red);
    assert_eq!(red, expect);
    println!("self-test OK (GF(2^8) mod 0x11B NEON kernels and F_251 kernels bit-exact vs scalar)");
}

fn main() {
    self_test();
    let mut rng = Rng(0xdead_beef_cafe_f00d);

    println!("\n== Hot-cache kernel throughput (one row, repeated; best of 7) ==");
    println!("{:>4} | {:>14} {:>14} {:>14} {:>14} {:>14} | {:>12} {:>12} | {:>12} {:>12}",
        "n", "F251 axpy_u32", "GF tbl axpy", "GF pmull lazy", "GF pmull red", "F251 rowelim",
        "F251 dot", "GF dot", "F251 red u32", "GF red u16");
    for &n in &[156usize, 228, 306] {
        let src251: Vec<u8> = (0..n).map(|_| rng.f251()).collect();
        let src256: Vec<u8> = (0..n).map(|_| rng.byte()).collect();
        let b251: Vec<u8> = (0..n).map(|_| rng.f251()).collect();
        let mut acc32 = vec![0u32; n];
        let mut acc16 = vec![0u16; n];
        let mut acc8 = vec![0u8; n];
        let mut row251 = b251.clone();
        // Use 64 coefficients cycled so the table build is included (as in encaps: one coeff per M_i row group)
        let coeffs: Vec<u8> = (0..64).map(|_| rng.f251()).collect();
        let mut ci = 0usize;
        let t_f251 = bench(|| {
            ci = (ci + 1) & 63;
            f251_axpy_u32(black_box(&mut acc32), coeffs[ci], black_box(&src251));
        }, 20.0);
        let t_tbl = bench(|| {
            ci = (ci + 1) & 63;
            gf_axpy_tbl(black_box(&mut acc8), coeffs[ci], black_box(&src256));
        }, 20.0);
        let t_lazy = bench(|| {
            ci = (ci + 1) & 63;
            gf_axpy_pmull_lazy(black_box(&mut acc16), coeffs[ci], black_box(&src256));
        }, 20.0);
        let t_red = bench(|| {
            ci = (ci + 1) & 63;
            gf_axpy_pmull_red(black_box(&mut acc8), coeffs[ci], black_box(&src256));
        }, 20.0);
        let t_rowelim = bench(|| {
            ci = (ci + 1) & 63;
            f251_row_elim(black_box(&mut row251), coeffs[ci], black_box(&src251));
        }, 20.0);
        let t_dot251 = bench(|| {
            black_box(f251_dot(black_box(&src251), black_box(&b251)));
        }, 20.0);
        let t_dot256 = bench(|| {
            black_box(gf_dot_pmull(black_box(&src256), black_box(&src256)));
        }, 20.0);
        let mut out = vec![0u8; n];
        let t_r32 = bench(|| {
            f251_reduce_u32_scalar(black_box(&acc32), black_box(&mut out));
        }, 20.0);
        let t_r16 = bench(|| {
            gf_reduce_u16(black_box(&acc16), black_box(&mut out));
        }, 20.0);
        let per = |t: f64| t / n as f64;
        println!("{:>4} | {:>10.3} ns/e {:>10.3} ns/e {:>10.3} ns/e {:>10.3} ns/e {:>10.3} ns/e | {:>8.3} ns/e {:>8.3} ns/e | {:>8.3} ns/e {:>8.3} ns/e",
            n, per(t_f251), per(t_tbl), per(t_lazy), per(t_red), per(t_rowelim), per(t_dot251), per(t_dot256), per(t_r32), per(t_r16));
        black_box((&acc32, &acc16, &acc8, &row251));
    }

    println!("\n== Encaps-shaped kernel: C = sum_(i<K) r_i M_i, M_i pre-expanded in memory, 1 thread ==");
    println!("   (includes final reduction; 'L1-resident' variant reuses one M to isolate compute)");
    for &(name, n, k) in &[("L1 (52,156,101,40)", 156usize, 101usize), ("L3 (76,228,152,60)", 228, 152), ("L5 (102,306,202,82)", 306, 202), ("old L1 (62,186,124,38)", 186, 124)] {
        let nn = n * n;
        let m251: Vec<u8> = (0..k * nn).map(|_| rng.f251()).collect();
        let m256: Vec<u8> = (0..k * nn).map(|_| rng.byte()).collect();
        let r251: Vec<u8> = (0..k).map(|_| rng.f251()).collect();
        let r256: Vec<u8> = (0..k).map(|_| rng.byte()).collect();
        let mut acc32 = vec![0u32; nn];
        let mut acc16 = vec![0u16; nn];
        let mut acc8 = vec![0u8; nn];
        let mut out = vec![0u8; nn];
        let mut run251 = |stride: usize| {
            acc32.iter_mut().for_each(|x| *x = 0);
            for i in 0..k {
                let m = &m251[(i * stride) * nn..(i * stride + 1) * nn];
                for row in 0..n {
                    f251_axpy_u32(&mut acc32[row * n..(row + 1) * n], r251[i], &m[row * n..(row + 1) * n]);
                }
            }
            f251_reduce_u32_scalar(&acc32, &mut out);
            black_box(&out);
        };
        let t251 = bench(|| run251(1), 200.0);
        let t251_hot = bench(|| run251(0), 200.0);
        let mut runtbl = |stride: usize| {
            acc8.iter_mut().for_each(|x| *x = 0);
            for i in 0..k {
                let m = &m256[(i * stride) * nn..(i * stride + 1) * nn];
                // one table build per coefficient for the whole matrix (as a real impl would do)
                gf_axpy_tbl(&mut acc8, r256[i], m);
            }
            black_box(&acc8);
        };
        let ttbl = bench(|| runtbl(1), 200.0);
        let ttbl_hot = bench(|| runtbl(0), 200.0);
        let mut runtbl_rows = |stride: usize| {
            acc8.iter_mut().for_each(|x| *x = 0);
            for i in 0..k {
                let m = &m256[(i * stride) * nn..(i * stride + 1) * nn];
                for row in 0..n {
                    // per-row call incl. table rebuild (matches the streaming encaps loop structure)
                    gf_axpy_tbl(&mut acc8[row * n..(row + 1) * n], r256[i], &m[row * n..(row + 1) * n]);
                }
            }
            black_box(&acc8);
        };
        let ttblr = bench(|| runtbl_rows(1), 200.0);
        let mut runlazy = |stride: usize| {
            acc16.iter_mut().for_each(|x| *x = 0);
            for i in 0..k {
                let m = &m256[(i * stride) * nn..(i * stride + 1) * nn];
                gf_axpy_pmull_lazy(&mut acc16, r256[i], m);
            }
            gf_reduce_u16(&acc16, &mut out);
            black_box(&out);
        };
        let tlazy = bench(|| runlazy(1), 200.0);
        let tlazy_hot = bench(|| runlazy(0), 200.0);
        let macs = (k * nn) as f64;
        println!("{name:<24} K*n^2={:>5.2}M | F251 axpy_u32: {:>6.3} ms (hot {:>6.3}) | GF tbl: {:>6.3} ms (hot {:>6.3}; per-row tables {:>6.3}) | GF pmull-lazy: {:>6.3} ms (hot {:>6.3}) | speedup tbl/F251 = {:.2}x (hot {:.2}x)",
            macs / 1e6, t251 / 1e6, t251_hot / 1e6, ttbl / 1e6, ttbl_hot / 1e6, ttblr / 1e6, tlazy / 1e6, tlazy_hot / 1e6, t251 / ttbl, t251_hot / ttbl_hot);
    }

    println!("\n== Gauss-Jordan elimination kernel (decaps solve: 3n x (K+1) system, one branch) ==");
    for &(name, n, k) in &[("L1", 156usize, 101usize), ("L3", 228, 152), ("L5", 306, 202)] {
        let m = 3 * n;
        let w = k + 1;
        let base251: Vec<u8> = (0..m * w).map(|_| rng.f251()).collect();
        let base256: Vec<u8> = (0..m * w).map(|_| rng.byte()).collect();
        let mut a251 = base251.clone();
        let mut a256 = base256.clone();
        // Fixed-schedule full elimination: for each column c, eliminate all rows with the pivot row
        // (models the constant-time RREF; pivot search/swaps/inversion omitted in both)
        let t251 = bench(|| {
            a251.copy_from_slice(&base251);
            let mut piv = vec![0u8; w];
            for c in 0..k {
                piv[c..].copy_from_slice(&a251[c * w + c..(c + 1) * w]);
                for i in 0..m {
                    if i != c {
                        let f = a251[i * w + c];
                        let nf = (251 - f as u32) as u8 % 251;
                        f251_row_elim(&mut a251[i * w + c..(i + 1) * w], nf, &piv[c..]);
                    }
                }
            }
            black_box(&a251);
        }, 200.0);
        let t256 = bench(|| {
            a256.copy_from_slice(&base256);
            let mut piv = vec![0u8; w];
            for c in 0..k {
                piv[c..].copy_from_slice(&a256[c * w + c..(c + 1) * w]);
                for i in 0..m {
                    if i != c {
                        let f = a256[i * w + c];
                        gf_axpy_tbl(&mut a256[i * w + c..(i + 1) * w], f, &piv[c..]);
                    }
                }
            }
            black_box(&a256);
        }, 200.0);
        let mut a256b = base256.clone();
        let t256b = bench(|| {
            a256b.copy_from_slice(&base256);
            let mut piv = vec![0u8; w];
            for c in 0..k {
                piv[c..].copy_from_slice(&a256b[c * w + c..(c + 1) * w]);
                for i in 0..m {
                    if i != c {
                        let f = a256b[i * w + c];
                        gf_axpy_pmull_red(&mut a256b[i * w + c..(i + 1) * w], f, &piv[c..]);
                    }
                }
            }
            black_box(&a256b);
        }, 200.0);
        println!("{name}: {m} x {w}: F251 row_elim {:.3} ms | GF tbl {:.3} ms ({:.2}x) | GF pmull+reduce {:.3} ms ({:.2}x)", t251 / 1e6, t256 / 1e6, t251 / t256, t256b / 1e6, t251 / t256b);
    }

    println!("\n== Sampling costs (scalar Keccak-f[1600] as in xof.rs; rejection loop as in squeeze_fp_public) ==");
    let mut st = [0u64; 25];
    let t_perm = bench(|| { keccak::perm(black_box(&mut st)); }, 50.0);
    println!("scalar Keccak-f[1600]: {:.1} ns/permutation", t_perm);
    for &(name, o, n, k, re) in &[("L1", 52usize, 156usize, 101usize, 40usize), ("L3", 76, 228, 152, 60), ("L5", 102, 306, 202, 82)] {
        let uv = 2 * n * re; // U and V elements
        let perms251 = ((8 * uv + 8 * k) as f64 / 136.0).ceil();
        let perms256 = ((uv + k) as f64 / 136.0).ceil();
        // public expansion: K * (n^2 - o^2) elements; rejection compaction loop vs plain copy
        let cnt = k * (n * n - o * o);
        let raw: Vec<u8> = (0..cnt + cnt / 40 + 256).map(|_| rng.byte()).collect();
        let mut outv = vec![0u8; cnt];
        let t_rej = bench(|| {
            let mut filled = 0usize;
            let mut pos = 0usize;
            while filled < cnt {
                let need = cnt - filled;
                let req = core::cmp::min(256, need + (need >> 4) + 16);
                for &b in &raw[pos..pos + req] {
                    if b < 251 {
                        outv[filled] = b;
                        filled += 1;
                        if filled == cnt { break; }
                    }
                }
                pos += req;
            }
            black_box(&outv);
        }, 50.0);
        let t_cpy = bench(|| { outv.copy_from_slice(&raw[..cnt]); black_box(&outv); }, 50.0);
        let perms_pub251 = (cnt as f64 * 256.0 / 251.0 / 168.0).ceil();
        let perms_pub256 = (cnt as f64 / 168.0).ceil();
        println!("{name}: SHAKE256 for (r,U,V): F251 {perms251:.0} perms ({:.3} ms) vs F256 {perms256:.0} perms ({:.3} ms) | public expansion {cnt} elems: SHAKE128 perms F251 >= {perms_pub251:.0} vs F256 {perms_pub256:.0}; rejection loop {:.3} ms vs copy {:.3} ms",
            perms251 * t_perm / 1e6, perms256 * t_perm / 1e6, t_rej / 1e6, t_cpy / 1e6);
    }
}
