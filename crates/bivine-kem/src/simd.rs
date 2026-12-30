//! Constant-time GF(2^8) slice kernels for ARM64 NEON (`aarch64`), x86_64 AVX2 (PSHUFB) and
//! AVX2 + GFNI (`vgf2p8mulb`), with a portable SWAR fallback on every other target.
//!
//! No branch and no memory address depends on field data. Products are register shuffles
//! (`TBL`, `PSHUFB`) indexed by the nibbles of the data, `GF2P8MULB`, `PMULL`, or, in the
//! portable code, byte masks made with shifts and subtractions (`(m << 8) - m`), so there is
//! no table in memory and no 64-bit multiply. Every vector kernel is checked bit-exact against
//! the scalar reference in the tests, over every tail length.
//!
//! A multiplier used for more than one product is prepared once as a [`MulTab`]: its two
//! 16-entry nibble tables `lo[k] = c * k` and `hi[k] = c * (k << 4)`. Subtraction is XOR, so
//! row elimination is the same kernel as `axpy`.

use crate::ct::opaque;
use crate::field::Fp;

/// Index of the lowest set bit of `k` for `k = 1..16` (entry 0 unused).
const LOWEST_BIT: [u8; 16] = [0, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0];

// ---------------------------------------------------------------------------------------------
// Prepared multipliers
// ---------------------------------------------------------------------------------------------

/// `v * x mod 0x11B`, branch-free (the reduction mask goes through `opaque`, so LLVM cannot
/// turn the masked XOR into a branch on the top bit).
#[inline(always)]
fn xtime(v: u8) -> u8 {
    (v << 1) ^ (0x1B & opaque(0u8.wrapping_sub(v >> 7)))
}

/// A multiplier `c` prepared for repeated use: `lo[k] = c * k`, `hi[k] = c * (k << 4)`.
/// The tables are built with fixed (public) indices only. They may hold secret data; callers
/// that keep them in scratch wipe them with the rest of the scratch.
///
/// `repr(C)` with alignment 1 and no padding, so caller byte scratch can hold tables
/// ([`tabs_in`]); the kernels load them with unaligned vector loads.
#[derive(Copy, Clone, PartialEq, Eq)]
#[repr(C)]
pub struct MulTab {
    lo: [u8; 16],
    hi: [u8; 16],
}

impl core::fmt::Debug for MulTab {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("MulTab([REDACTED])")
    }
}

impl Default for MulTab {
    fn default() -> Self {
        Self::ZERO
    }
}

impl MulTab {
    /// The multiplier 0.
    pub const ZERO: Self = Self { lo: [0; 16], hi: [0; 16] };

    /// Prepare `c` (constant time: eight `xtime` steps and XORs at fixed indices).
    #[inline]
    pub fn new(c: Fp) -> Self {
        let mut p = [0u8; 8];
        let mut v = c.value();
        for pi in p.iter_mut() {
            *pi = v;
            v = xtime(v);
        }
        let mut lo = [0u8; 16];
        let mut hi = [0u8; 16];
        for k in 1usize..16 {
            #[allow(clippy::manual_isolate_lowest_one)] // older toolchains lack the method
            let low = k & k.wrapping_neg();
            // index of that bit, from a table at the public counter `k` (`trailing_zeros` is
            // TZCNT/BSF, which is not on Intel's DOIT list, when LLVM does not unroll the loop)
            let bit = LOWEST_BIT[k] as usize;
            lo[k] = lo[k ^ low] ^ p[bit];
            hi[k] = hi[k ^ low] ^ p[bit + 4];
        }
        Self { lo, hi }
    }

    /// The multiplier itself.
    #[inline(always)]
    pub fn scalar(&self) -> Fp {
        Fp::new(self.lo[1])
    }

    /// `c * x^i` for `i = 0..8` (fixed table positions).
    #[inline(always)]
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    fn powers(&self) -> [u8; 8] {
        [self.lo[1], self.lo[2], self.lo[4], self.lo[8], self.hi[1], self.hi[2], self.hi[4], self.hi[8]]
    }

    /// Overwrite with zeros (volatile).
    #[inline]
    pub fn zeroize(&mut self) {
        crate::field::zeroize_bytes(&mut self.lo);
        crate::field::zeroize_bytes(&mut self.hi);
    }
}

/// Prepare `cs[j]` into `out[j]` for `j < min(cs.len(), out.len())`.
#[inline]
pub fn mul_tabs(cs: &[Fp], out: &mut [MulTab]) {
    for (o, &c) in out.iter_mut().zip(cs) {
        *o = MulTab::new(c);
    }
}

/// Bytes of scratch one [`MulTab`] occupies in [`tabs_in`].
pub const TAB_BYTES: usize = core::mem::size_of::<MulTab>();

/// View field-element scratch as `buf.len() / TAB_BYTES` prepared multipliers (no allocation;
/// lets `no_std` callers keep tables in their `Fp` scratch, which they wipe as usual).
#[inline]
pub fn tabs_in(buf: &mut [Fp]) -> &mut [MulTab] {
    const _: () = assert!(core::mem::size_of::<MulTab>() == 32 && core::mem::align_of::<MulTab>() == 1);
    let n = buf.len() / TAB_BYTES;
    // SAFETY: `MulTab` is `repr(C)` of two `[u8; 16]`: size 32, alignment 1, no padding, and every
    // bit pattern is a valid value. The view covers `n * 32 <= buf.len()` bytes of `buf`, which it
    // borrows mutably for its whole lifetime.
    unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut MulTab, n) }
}

/// Wipe prepared multipliers (volatile).
#[inline]
pub fn zeroize_tabs(t: &mut [MulTab]) {
    for x in t.iter_mut() {
        // SAFETY: valid, aligned, exclusive reference to a `Copy` value.
        unsafe { core::ptr::write_volatile(x, MulTab::ZERO) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

// ---------------------------------------------------------------------------------------------
// Scalar references (tests and short tails)
// ---------------------------------------------------------------------------------------------

/// Scalar reference dot product.
#[inline]
pub fn dot_fp_scalar(a: &[Fp], b: &[Fp]) -> Fp {
    assert_eq!(a.len(), b.len());
    let mut acc = 0u16;
    for i in 0..a.len() {
        acc ^= crate::field::clmul8(a[i].value(), b[i].value());
    }
    Fp::new(crate::field::reduce15(acc))
}

/// Scalar reference `dst[j] += c * src[j]`.
#[inline]
pub fn axpy_scalar(dst: &mut [Fp], c: Fp, src: &[Fp]) {
    assert_eq!(dst.len(), src.len());
    for j in 0..dst.len() {
        dst[j] += c * src[j];
    }
}

/// Scalar reference constant-time row elimination: `dst[j] = dst[j] - factor * piv[j]`.
#[inline]
pub fn ct_row_elim_scalar(dst: &mut [Fp], factor: Fp, piv: &[Fp]) {
    axpy_scalar(dst, factor, piv)
}

/// Scalar reference constant-time conditional swap of two `Fp` slices.
#[inline]
pub fn ct_cswap_slice_scalar(a: &mut [Fp], b: &mut [Fp], mask: u8) {
    assert_eq!(a.len(), b.len());
    for j in 0..a.len() {
        let va = a[j];
        let vb = b[j];
        a[j] = Fp::ct_select(vb, va, mask);
        b[j] = Fp::ct_select(va, vb, mask);
    }
}

/// Scalar reference constant-time masked select: `dst[j] = select(if_true[j], dst[j], mask)`.
#[inline]
pub fn ct_select_into_scalar(dst: &mut [Fp], if_true: &[Fp], mask: u8) {
    assert_eq!(dst.len(), if_true.len());
    for j in 0..dst.len() {
        dst[j] = Fp::ct_select(if_true[j], dst[j], mask);
    }
}

/// Scalar reference constant-time fused elimination + pivot-row writeback:
/// `dst[j] = select(piv[j], dst[j] - eff_factor * piv[j], pm)`.
#[inline]
pub fn ct_elim_or_write_scalar(dst: &mut [Fp], eff_factor: Fp, piv: &[Fp], pm: u8) {
    assert_eq!(dst.len(), piv.len());
    for j in 0..dst.len() {
        let elim = dst[j] - eff_factor * piv[j];
        dst[j] = Fp::ct_select(piv[j], elim, pm);
    }
}

// ---------------------------------------------------------------------------------------------
// Portable SWAR backend (one machine word of bytes at a time)
// ---------------------------------------------------------------------------------------------

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) mod portable {
    use super::MulTab;
    use crate::field::Fp;

    const W: usize = core::mem::size_of::<usize>();
    /// `0x0101...01`.
    const LSB: usize = usize::MAX / 255;

    #[inline(always)]
    fn ld(b: &[u8]) -> usize {
        let mut w = [0u8; W];
        w.copy_from_slice(&b[..W]);
        usize::from_le_bytes(w)
    }

    #[inline(always)]
    fn st(b: &mut [u8], v: usize) {
        b[..W].copy_from_slice(&v.to_le_bytes());
    }

    /// 0x00/0xFF in every byte of `m` that holds 0/1 (`(m << 8) - m`: no carry between bytes;
    /// a shift out of the top byte wraps as it should). The barrier keeps LLVM from folding the
    /// pair into `m * 255`, a data-dependent `__mulsi3` call on RISC-V without M.
    #[inline(always)]
    fn widen(m: usize) -> usize {
        crate::ct::opaque(m << 8).wrapping_sub(m)
    }

    /// `c * x^i` replicated into every byte, `i = 0..8`.
    #[inline(always)]
    fn power_words(t: &MulTab) -> [usize; 8] {
        t.powers().map(bcast)
    }

    /// `p` in every byte. Doubling shift-ORs with a barrier at each step: LLVM folds a plain
    /// broadcast (`[p; W]`, or `p * LSB`) into a multiply, which is `__mulsi3`, a variable-time
    /// loop, on RISC-V without M.
    #[inline(always)]
    fn bcast(p: u8) -> usize {
        let mut x = p as usize;
        let mut sh = 8;
        while sh < 8 * W {
            x |= crate::ct::opaque(x) << sh;
            sh <<= 1;
        }
        x
    }

    /// `c * s` for every byte `s` of `w`.
    #[inline(always)]
    fn mul_word(k: &[usize; 8], w: usize) -> usize {
        let mut acc = 0usize;
        for (i, &ki) in k.iter().enumerate() {
            acc ^= widen((w >> i) & LSB) & ki;
        }
        acc
    }

    #[inline(always)]
    fn apply<const ACC: bool>(dst: &mut [u8], t: &MulTab, src: &[u8]) {
        assert_eq!(dst.len(), src.len());
        let k = power_words(t);
        let full = dst.len() - dst.len() % W;
        let mut i = 0;
        while i < full {
            let p = mul_word(&k, ld(&src[i..]));
            let v = if ACC { ld(&dst[i..]) ^ p } else { p };
            st(&mut dst[i..], v);
            i += W;
        }
        if i < dst.len() {
            let n = dst.len() - i;
            let mut sb = [0u8; W];
            sb[..n].copy_from_slice(&src[i..]);
            let p = mul_word(&k, usize::from_le_bytes(sb)).to_le_bytes();
            for (d, pb) in dst[i..].iter_mut().zip(p) {
                *d = if ACC { *d ^ pb } else { pb };
            }
        }
    }

    #[inline(always)]
    pub fn madd(dst: &mut [Fp], t: &MulTab, src: &[Fp]) {
        apply::<true>(Fp::slice_as_bytes_mut(dst), t, Fp::slice_as_bytes(src))
    }

    #[inline(always)]
    pub fn mul(dst: &mut [Fp], t: &MulTab, src: &[Fp]) {
        apply::<false>(Fp::slice_as_bytes_mut(dst), t, Fp::slice_as_bytes(src))
    }

    /// Bit-sliced dot product: `acc[i]` collects (per byte lane) the XOR of the `a` bytes whose
    /// `b` byte has bit `i` set; the result is `sum_i x^i * (XOR of the lanes of acc[i])`.
    #[inline(always)]
    pub fn dot(a: &[Fp], b: &[Fp]) -> Fp {
        assert_eq!(a.len(), b.len());
        let (a, b) = (Fp::slice_as_bytes(a), Fp::slice_as_bytes(b));
        let mut acc = [0usize; 8];
        let full = a.len() - a.len() % W;
        let mut step = |wa: usize, wb: usize| {
            for (i, ai) in acc.iter_mut().enumerate() {
                *ai ^= wa & widen((wb >> i) & LSB);
            }
        };
        let mut i = 0;
        while i < full {
            step(ld(&a[i..]), ld(&b[i..]));
            i += W;
        }
        if i < a.len() {
            let n = a.len() - i;
            let (mut xa, mut xb) = ([0u8; W], [0u8; W]);
            xa[..n].copy_from_slice(&a[i..]);
            xb[..n].copy_from_slice(&b[i..]);
            step(usize::from_le_bytes(xa), usize::from_le_bytes(xb));
        }
        // Horner over the bit planes, from x^7 down to x^0
        let mut r = Fp::ZERO;
        let x = Fp::new(2);
        for ai in acc.iter().rev() {
            let mut f = *ai;
            let mut sh = W * 4;
            while sh >= 8 {
                f ^= f >> sh;
                sh /= 2;
            }
            r = r * x + Fp::new(f as u8);
        }
        r
    }
}

// ---------------------------------------------------------------------------------------------
// aarch64 NEON: TBL products, PMULL dot product
// ---------------------------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::MulTab;
    use crate::field::Fp;
    use core::arch::aarch64::*;

    /// Reduction tables for PMULL products: the high-byte nibble `h` contributes
    /// `(h * x^8) mod p` and `(h * x^12) mod p`.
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

    #[inline(always)]
    unsafe fn ld(p: *const u8) -> uint8x16_t {
        unsafe { vld1q_u8(p) }
    }

    #[inline(always)]
    unsafe fn st(p: *mut u8, v: uint8x16_t) {
        unsafe { vst1q_u8(p, v) }
    }

    #[inline(always)]
    unsafe fn tables(t: &MulTab) -> uint8x16x2_t {
        unsafe { uint8x16x2_t(ld(t.lo.as_ptr()), ld(t.hi.as_ptr())) }
    }

    #[inline(always)]
    unsafe fn mul16(s: uint8x16_t, t: uint8x16x2_t) -> uint8x16_t {
        unsafe { veorq_u8(vqtbl1q_u8(t.0, vandq_u8(s, vdupq_n_u8(0x0F))), vqtbl1q_u8(t.1, vshrq_n_u8::<4>(s))) }
    }

    /// Reduce 16 unreduced carry-less products (two u16x8) to 16 field bytes.
    #[inline(always)]
    unsafe fn reduce16(p_lo: uint16x8_t, p_hi: uint16x8_t) -> uint8x16_t {
        unsafe {
            let t1 = ld(RED.0.as_ptr());
            let t2 = ld(RED.1.as_ptr());
            let b0 = vreinterpretq_u8_u16(p_lo);
            let b1 = vreinterpretq_u8_u16(p_hi);
            let lo = vuzp1q_u8(b0, b1);
            let hi = vuzp2q_u8(b0, b1);
            let r = veorq_u8(vqtbl1q_u8(t1, vandq_u8(hi, vdupq_n_u8(0x0F))), vqtbl1q_u8(t2, vshrq_n_u8::<4>(hi)));
            veorq_u8(lo, r)
        }
    }

    /// `dst ^= c * src` (or `dst = c * src` if `!ACC`). Slices of 16 bytes or more end with one
    /// overlapping vector computed from the original `dst` before the loop.
    #[inline(always)]
    unsafe fn apply<const ACC: bool>(dst: &mut [u8], t: &MulTab, src: &[u8]) {
        let len = dst.len();
        assert_eq!(len, src.len());
        if len < 16 {
            let c = t.scalar();
            for (d, &s) in dst.iter_mut().zip(src) {
                let p = (c * Fp::new(s)).value();
                *d = if ACC { *d ^ p } else { p };
            }
            return;
        }
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        unsafe {
            let tt = tables(t);
            let last = len - 16;
            let mut rl = mul16(ld(sp.add(last)), tt);
            if ACC {
                rl = veorq_u8(rl, ld(dp.add(last)));
            }
            let mut i = 0;
            while i + 32 <= len {
                let (mut m0, mut m1) = (mul16(ld(sp.add(i)), tt), mul16(ld(sp.add(i + 16)), tt));
                if ACC {
                    m0 = veorq_u8(m0, ld(dp.add(i)));
                    m1 = veorq_u8(m1, ld(dp.add(i + 16)));
                }
                st(dp.add(i), m0);
                st(dp.add(i + 16), m1);
                i += 32;
            }
            if i + 16 <= len {
                let mut m0 = mul16(ld(sp.add(i)), tt);
                if ACC {
                    m0 = veorq_u8(m0, ld(dp.add(i)));
                }
                st(dp.add(i), m0);
            }
            st(dp.add(last), rl);
        }
    }

    #[inline]
    pub fn madd(dst: &mut [Fp], t: &MulTab, src: &[Fp]) {
        unsafe { apply::<true>(Fp::slice_as_bytes_mut(dst), t, Fp::slice_as_bytes(src)) }
    }

    #[inline]
    pub fn mul(dst: &mut [Fp], t: &MulTab, src: &[Fp]) {
        unsafe { apply::<false>(Fp::slice_as_bytes_mut(dst), t, Fp::slice_as_bytes(src)) }
    }

    /// `d_k ^= c_k * src` for three multipliers sharing one source (one load and one nibble
    /// split per source vector).
    #[inline]
    pub fn madd3(d0: &mut [Fp], d1: &mut [Fp], d2: &mut [Fp], t: [&MulTab; 3], src: &[Fp]) {
        let len = src.len();
        assert!(d0.len() == len && d1.len() == len && d2.len() == len);
        if len < 16 {
            madd(d0, t[0], src);
            madd(d1, t[1], src);
            madd(d2, t[2], src);
            return;
        }
        unsafe {
            let (p0, p1, p2) = (d0.as_mut_ptr() as *mut u8, d1.as_mut_ptr() as *mut u8, d2.as_mut_ptr() as *mut u8);
            let sp = src.as_ptr() as *const u8;
            let tt = [tables(t[0]), tables(t[1]), tables(t[2])];
            let m = vdupq_n_u8(0x0F);
            let prod = |x: uint8x16x2_t, lo: uint8x16_t, hi: uint8x16_t| veorq_u8(vqtbl1q_u8(x.0, lo), vqtbl1q_u8(x.1, hi));
            let last = len - 16;
            let sl = ld(sp.add(last));
            let (ll, hl) = (vandq_u8(sl, m), vshrq_n_u8::<4>(sl));
            let r0 = veorq_u8(ld(p0.add(last)), prod(tt[0], ll, hl));
            let r1 = veorq_u8(ld(p1.add(last)), prod(tt[1], ll, hl));
            let r2 = veorq_u8(ld(p2.add(last)), prod(tt[2], ll, hl));
            let mut i = 0;
            while i + 16 <= len {
                let s = ld(sp.add(i));
                let (lo, hi) = (vandq_u8(s, m), vshrq_n_u8::<4>(s));
                st(p0.add(i), veorq_u8(ld(p0.add(i)), prod(tt[0], lo, hi)));
                st(p1.add(i), veorq_u8(ld(p1.add(i)), prod(tt[1], lo, hi)));
                st(p2.add(i), veorq_u8(ld(p2.add(i)), prod(tt[2], lo, hi)));
                i += 16;
            }
            st(p0.add(last), r0);
            st(p1.add(last), r1);
            st(p2.add(last), r2);
        }
    }

    /// PMULL dot product: unreduced 15-bit carry-less products XORed into u16 lanes, one
    /// reduction at the end.
    #[inline]
    pub fn dot(a: &[Fp], b: &[Fp]) -> Fp {
        let len = a.len();
        assert_eq!(len, b.len());
        if len < 16 {
            return super::dot_fp_scalar(a, b);
        }
        let (ap, bp) = (a.as_ptr() as *const u8, b.as_ptr() as *const u8);
        unsafe {
            let mut acc0 = vdupq_n_u16(0);
            let mut acc1 = vdupq_n_u16(0);
            let mut step = |va: uint8x16_t, vb: uint8x16_t| {
                let (pa, pb) = (vreinterpretq_p8_u8(va), vreinterpretq_p8_u8(vb));
                acc0 = veorq_u16(acc0, vreinterpretq_u16_p16(vmull_p8(vget_low_p8(pa), vget_low_p8(pb))));
                acc1 = veorq_u16(acc1, vreinterpretq_u16_p16(vmull_high_p8(pa, pb)));
            };
            let mut i = 0;
            while i + 16 <= len {
                step(ld(ap.add(i)), ld(bp.add(i)));
                i += 16;
            }
            if i < len {
                // overlapping last vector; the lanes already counted are masked off
                let off = len - 16;
                let keep = vcgeq_u8(ld(IDX.as_ptr()), vdupq_n_u8((i - off) as u8));
                step(vandq_u8(ld(ap.add(off)), keep), ld(bp.add(off)));
            }
            let v = reduce16(acc0, acc1);
            let w = vget_lane_u64::<0>(vreinterpret_u64_u8(veor_u8(vget_low_u8(v), vget_high_u8(v))));
            let w = w ^ (w >> 32);
            let w = w ^ (w >> 16);
            Fp::new((w ^ (w >> 8)) as u8)
        }
    }

    /// `or_i (a[i] & m[i])`.
    #[inline]
    pub fn and_or(a: &[u8], m: &[u8]) -> u8 {
        let len = a.len();
        assert!(m.len() >= len);
        let mut r = 0u8;
        let mut i = 0;
        unsafe {
            let mut acc = vdupq_n_u8(0);
            while i + 16 <= len {
                acc = vorrq_u8(acc, vandq_u8(ld(a.as_ptr().add(i)), ld(m.as_ptr().add(i))));
                i += 16;
            }
            let w = vget_lane_u64::<0>(vreinterpret_u64_u8(vorr_u8(vget_low_u8(acc), vget_high_u8(acc))));
            let w = w | (w >> 32);
            let w = w | (w >> 16);
            r |= (w | (w >> 8)) as u8;
        }
        while i < len {
            r |= a[i] & m[i];
            i += 1;
        }
        r
    }

    #[inline]
    pub fn ct_cswap_slice(a: &mut [Fp], b: &mut [Fp], mask: u8) {
        let len = a.len();
        assert_eq!(len, b.len());
        let a_ptr = a.as_mut_ptr() as *mut u8;
        let b_ptr = b.as_mut_ptr() as *mut u8;
        let mut i = 0usize;
        unsafe {
            let vm = vdupq_n_u8(mask);
            while i + 16 <= len {
                let va = vld1q_u8(a_ptr.add(i));
                let vb = vld1q_u8(b_ptr.add(i));
                let na = vbslq_u8(vm, vb, va);
                let nb = vbslq_u8(vm, va, vb);
                vst1q_u8(a_ptr.add(i), na);
                vst1q_u8(b_ptr.add(i), nb);
                i += 16;
            }
        }
        while i < len {
            let va = a[i];
            let vb = b[i];
            a[i] = Fp::ct_select(vb, va, mask);
            b[i] = Fp::ct_select(va, vb, mask);
            i += 1;
        }
    }

    #[inline]
    pub fn ct_select_into(dst: &mut [Fp], if_true: &[Fp], mask: u8) {
        let len = dst.len();
        assert_eq!(len, if_true.len());
        let d_ptr = dst.as_mut_ptr() as *mut u8;
        let t_ptr = if_true.as_ptr() as *const u8;
        let mut i = 0usize;
        unsafe {
            let vm = vdupq_n_u8(mask);
            while i + 16 <= len {
                let vd = vld1q_u8(d_ptr.add(i));
                let vt = vld1q_u8(t_ptr.add(i));
                vst1q_u8(d_ptr.add(i), vbslq_u8(vm, vt, vd));
                i += 16;
            }
        }
        while i < len {
            dst[i] = Fp::ct_select(if_true[i], dst[i], mask);
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// x86_64: AVX2 PSHUFB and AVX2 + GFNI
// ---------------------------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", any(feature = "std", target_feature = "avx2")))]
mod avx2 {
    use super::MulTab;
    use crate::field::Fp;
    use core::arch::x86_64::*;

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn ld32(p: *const u8) -> __m256i {
        unsafe { _mm256_loadu_si256(p as *const __m256i) }
    }
    #[inline(always)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn st32(p: *mut u8, v: __m256i) {
        unsafe { _mm256_storeu_si256(p as *mut __m256i, v) }
    }
    #[inline(always)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn ld16(p: *const u8) -> __m128i {
        unsafe { _mm_loadu_si128(p as *const __m128i) }
    }
    #[inline(always)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn st16(p: *mut u8, v: __m128i) {
        unsafe { _mm_storeu_si128(p as *mut __m128i, v) }
    }

    /// `dst ^= f(src)` (or `dst = f(src)` if `!ACC`) over any length: 32 bytes or more end with
    /// one overlapping 32-byte vector computed from the original `dst` before the loop, 16..32
    /// bytes use two overlapping 16-byte vectors, shorter slices the scalar multiply.
    #[inline(always)]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn apply<const ACC: bool>(
        dst: &mut [u8],
        src: &[u8],
        c: Fp,
        f32: impl Fn(__m256i) -> __m256i,
        f16: impl Fn(__m128i) -> __m128i,
    ) {
        let len = dst.len();
        assert_eq!(len, src.len());
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        unsafe {
            if len >= 32 {
                let last = len - 32;
                let mut rl = f32(ld32(sp.add(last)));
                if ACC {
                    rl = _mm256_xor_si256(rl, ld32(dp.add(last)));
                }
                let mut i = 0;
                while i + 64 <= len {
                    let (mut r0, mut r1) = (f32(ld32(sp.add(i))), f32(ld32(sp.add(i + 32))));
                    if ACC {
                        r0 = _mm256_xor_si256(r0, ld32(dp.add(i)));
                        r1 = _mm256_xor_si256(r1, ld32(dp.add(i + 32)));
                    }
                    st32(dp.add(i), r0);
                    st32(dp.add(i + 32), r1);
                    i += 64;
                }
                if i + 32 <= len {
                    let mut r0 = f32(ld32(sp.add(i)));
                    if ACC {
                        r0 = _mm256_xor_si256(r0, ld32(dp.add(i)));
                    }
                    st32(dp.add(i), r0);
                }
                st32(dp.add(last), rl);
            } else if len >= 16 {
                let last = len - 16;
                let (mut r0, mut r1) = (f16(ld16(sp)), f16(ld16(sp.add(last))));
                if ACC {
                    r0 = _mm_xor_si128(r0, ld16(dp));
                    r1 = _mm_xor_si128(r1, ld16(dp.add(last)));
                }
                st16(dp, r0);
                st16(dp.add(last), r1);
            } else {
                for (d, &s) in dst.iter_mut().zip(src) {
                    let p = (c * Fp::new(s)).value();
                    *d = if ACC { *d ^ p } else { p };
                }
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    unsafe fn tables(t: &MulTab) -> (__m256i, __m256i) {
        unsafe {
            (
                _mm256_broadcastsi128_si256(ld16(t.lo.as_ptr())),
                _mm256_broadcastsi128_si256(ld16(t.hi.as_ptr())),
            )
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    unsafe fn pshufb32(s: __m256i, t: (__m256i, __m256i)) -> __m256i {
        let m = _mm256_set1_epi8(0x0F);
        _mm256_xor_si256(
            _mm256_shuffle_epi8(t.0, _mm256_and_si256(s, m)),
            _mm256_shuffle_epi8(t.1, _mm256_and_si256(_mm256_srli_epi16::<4>(s), m)),
        )
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    unsafe fn pshufb16(s: __m128i, t: (__m256i, __m256i)) -> __m128i {
        let m = _mm_set1_epi8(0x0F);
        _mm_xor_si128(
            _mm_shuffle_epi8(_mm256_castsi256_si128(t.0), _mm_and_si128(s, m)),
            _mm_shuffle_epi8(_mm256_castsi256_si128(t.1), _mm_and_si128(_mm_srli_epi16::<4>(s), m)),
        )
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn madd(dst: &mut [Fp], t: &MulTab, src: &[Fp]) {
        unsafe {
            let tt = tables(t);
            apply::<true>(Fp::slice_as_bytes_mut(dst), Fp::slice_as_bytes(src), t.scalar(), |s| pshufb32(s, tt), |s| pshufb16(s, tt))
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn mul(dst: &mut [Fp], t: &MulTab, src: &[Fp]) {
        unsafe {
            let tt = tables(t);
            apply::<false>(Fp::slice_as_bytes_mut(dst), Fp::slice_as_bytes(src), t.scalar(), |s| pshufb32(s, tt), |s| pshufb16(s, tt))
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn madd3(d0: &mut [Fp], d1: &mut [Fp], d2: &mut [Fp], t: [&MulTab; 3], src: &[Fp]) {
        let len = src.len();
        assert!(d0.len() == len && d1.len() == len && d2.len() == len);
        unsafe {
            if len < 32 {
                madd(d0, t[0], src);
                madd(d1, t[1], src);
                madd(d2, t[2], src);
                return;
            }
            let m = _mm256_set1_epi8(0x0F);
            let (p0, p1, p2) = (d0.as_mut_ptr() as *mut u8, d1.as_mut_ptr() as *mut u8, d2.as_mut_ptr() as *mut u8);
            let sp = src.as_ptr() as *const u8;
            let tt = [tables(t[0]), tables(t[1]), tables(t[2])];
            let prod = |x: (__m256i, __m256i), lo: __m256i, hi: __m256i| {
                _mm256_xor_si256(_mm256_shuffle_epi8(x.0, lo), _mm256_shuffle_epi8(x.1, hi))
            };
            let split = |s: __m256i| (_mm256_and_si256(s, m), _mm256_and_si256(_mm256_srli_epi16::<4>(s), m));
            let last = len - 32;
            let (ll, hl) = split(ld32(sp.add(last)));
            let r0 = _mm256_xor_si256(ld32(p0.add(last)), prod(tt[0], ll, hl));
            let r1 = _mm256_xor_si256(ld32(p1.add(last)), prod(tt[1], ll, hl));
            let r2 = _mm256_xor_si256(ld32(p2.add(last)), prod(tt[2], ll, hl));
            let mut i = 0;
            while i + 32 <= len {
                let (lo, hi) = split(ld32(sp.add(i)));
                st32(p0.add(i), _mm256_xor_si256(ld32(p0.add(i)), prod(tt[0], lo, hi)));
                st32(p1.add(i), _mm256_xor_si256(ld32(p1.add(i)), prod(tt[1], lo, hi)));
                st32(p2.add(i), _mm256_xor_si256(ld32(p2.add(i)), prod(tt[2], lo, hi)));
                i += 32;
            }
            st32(p0.add(last), r0);
            st32(p1.add(last), r1);
            st32(p2.add(last), r2);
        }
    }

    /// `or_i (a[i] & m[i])`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn and_or(a: &[u8], m: &[u8]) -> u8 {
        let len = a.len();
        assert!(m.len() >= len);
        unsafe {
            let mut acc = _mm256_setzero_si256();
            let mut i = 0;
            while i + 32 <= len {
                acc = _mm256_or_si256(acc, _mm256_and_si256(ld32(a.as_ptr().add(i)), ld32(m.as_ptr().add(i))));
                i += 32;
            }
            let x = _mm_or_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
            let x = _mm_or_si128(x, _mm_srli_si128::<8>(x));
            let x = _mm_or_si128(x, _mm_srli_si128::<4>(x));
            let x = _mm_or_si128(x, _mm_srli_si128::<2>(x));
            let x = _mm_or_si128(x, _mm_srli_si128::<1>(x));
            let mut r = _mm_cvtsi128_si32(x) as u8;
            for j in i..len {
                r |= a[j] & m[j];
            }
            r
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn ct_cswap_slice(a: &mut [Fp], b: &mut [Fp], mask: u8) {
        let len = a.len();
        assert_eq!(len, b.len());
        let a_ptr = a.as_mut_ptr() as *mut u8;
        let b_ptr = b.as_mut_ptr() as *mut u8;
        let mut i = 0usize;
        unsafe {
            let vm = _mm256_set1_epi8(mask as i8);
            while i + 32 <= len {
                let va = _mm256_loadu_si256(a_ptr.add(i) as *const __m256i);
                let vb = _mm256_loadu_si256(b_ptr.add(i) as *const __m256i);
                let na = _mm256_or_si256(_mm256_and_si256(vm, vb), _mm256_andnot_si256(vm, va));
                let nb = _mm256_or_si256(_mm256_and_si256(vm, va), _mm256_andnot_si256(vm, vb));
                _mm256_storeu_si256(a_ptr.add(i) as *mut __m256i, na);
                _mm256_storeu_si256(b_ptr.add(i) as *mut __m256i, nb);
                i += 32;
            }
        }
        while i < len {
            let va = a[i];
            let vb = b[i];
            a[i] = Fp::ct_select(vb, va, mask);
            b[i] = Fp::ct_select(va, vb, mask);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn ct_select_into(dst: &mut [Fp], if_true: &[Fp], mask: u8) {
        let len = dst.len();
        assert_eq!(len, if_true.len());
        let d_ptr = dst.as_mut_ptr() as *mut u8;
        let t_ptr = if_true.as_ptr() as *const u8;
        let mut i = 0usize;
        unsafe {
            let vm = _mm256_set1_epi8(mask as i8);
            while i + 32 <= len {
                let vd = _mm256_loadu_si256(d_ptr.add(i) as *const __m256i);
                let vt = _mm256_loadu_si256(t_ptr.add(i) as *const __m256i);
                let res = _mm256_or_si256(_mm256_and_si256(vm, vt), _mm256_andnot_si256(vm, vd));
                _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, res);
                i += 32;
            }
        }
        while i < len {
            dst[i] = Fp::ct_select(if_true[i], dst[i], mask);
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", any(feature = "std", all(target_feature = "avx2", target_feature = "gfni"))))]
mod gfni {
    use super::MulTab;
    use super::avx2::{apply, ld32};
    use crate::field::Fp;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2,gfni")]
    pub unsafe fn madd(dst: &mut [Fp], t: &MulTab, src: &[Fp]) {
        let c = t.scalar();
        let (v32, v16) = (_mm256_set1_epi8(c.value() as i8), _mm_set1_epi8(c.value() as i8));
        unsafe {
            apply::<true>(Fp::slice_as_bytes_mut(dst), Fp::slice_as_bytes(src), c, |s| _mm256_gf2p8mul_epi8(s, v32), |s| _mm_gf2p8mul_epi8(s, v16))
        }
    }

    #[target_feature(enable = "avx2,gfni")]
    pub unsafe fn mul(dst: &mut [Fp], t: &MulTab, src: &[Fp]) {
        let c = t.scalar();
        let (v32, v16) = (_mm256_set1_epi8(c.value() as i8), _mm_set1_epi8(c.value() as i8));
        unsafe {
            apply::<false>(Fp::slice_as_bytes_mut(dst), Fp::slice_as_bytes(src), c, |s| _mm256_gf2p8mul_epi8(s, v32), |s| _mm_gf2p8mul_epi8(s, v16))
        }
    }

    #[target_feature(enable = "avx2,gfni")]
    pub unsafe fn dot(a: &[Fp], b: &[Fp]) -> Fp {
        let len = a.len();
        assert_eq!(len, b.len());
        if len < 32 {
            return super::dot_fp_scalar(a, b);
        }
        let (ap, bp) = (a.as_ptr() as *const u8, b.as_ptr() as *const u8);
        unsafe {
            let mut acc = _mm256_setzero_si256();
            let mut i = 0;
            while i + 32 <= len {
                acc = _mm256_xor_si256(acc, _mm256_gf2p8mul_epi8(ld32(ap.add(i)), ld32(bp.add(i))));
                i += 32;
            }
            if i < len {
                // overlapping last vector; lanes below `i - off` were already counted
                let off = len - 32;
                let idx = _mm256_setr_epi8(
                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
                    27, 28, 29, 30, 31,
                );
                let keep = _mm256_cmpgt_epi8(idx, _mm256_set1_epi8((i - off) as i8 - 1));
                let va = _mm256_and_si256(ld32(ap.add(off)), keep);
                acc = _mm256_xor_si256(acc, _mm256_gf2p8mul_epi8(va, ld32(bp.add(off))));
            }
            let x = _mm_xor_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
            let x = _mm_xor_si128(x, _mm_srli_si128::<8>(x));
            let x = _mm_xor_si128(x, _mm_srli_si128::<4>(x));
            let x = _mm_xor_si128(x, _mm_srli_si128::<2>(x));
            let x = _mm_xor_si128(x, _mm_srli_si128::<1>(x));
            Fp::new(_mm_cvtsi128_si32(x) as u8)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------------------------

/// x86_64 kernel level: 2 = AVX2 + GFNI, 1 = AVX2 (PSHUFB), 0 = portable. Depends only on the
/// CPU, never on data.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn x86_level() -> u8 {
    #[cfg(feature = "std")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            if std::arch::is_x86_feature_detected!("gfni") {
                return 2;
            }
            return 1;
        }
        0
    }
    #[cfg(not(feature = "std"))]
    {
        if cfg!(all(target_feature = "avx2", target_feature = "gfni")) {
            2
        } else if cfg!(target_feature = "avx2") {
            1
        } else {
            0
        }
    }
}

/// Name of the kernel family this CPU runs (for benchmarks and logs).
pub fn backend_name() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        "NEON (TBL, PMULL)"
    }
    #[cfg(target_arch = "x86_64")]
    {
        match x86_level() {
            2 => "AVX2 + GFNI",
            1 => "AVX2 (PSHUFB)",
            _ => "portable SWAR",
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "portable SWAR"
    }
}

/// `dst[j] += c * src[j]` for the prepared multiplier `t`.
#[inline]
pub fn axpy_tab(dst: &mut [Fp], t: &MulTab, src: &[Fp]) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::madd(dst, t, src)
    }
    #[cfg(target_arch = "x86_64")]
    {
        match x86_level() {
            #[cfg(any(feature = "std", all(target_feature = "avx2", target_feature = "gfni")))]
            2 => unsafe { gfni::madd(dst, t, src) },
            #[cfg(any(feature = "std", target_feature = "avx2"))]
            1 => unsafe { avx2::madd(dst, t, src) },
            _ => portable::madd(dst, t, src),
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        portable::madd(dst, t, src)
    }
}

/// `dst[j] += c * src[j]`.
#[inline]
pub fn axpy(dst: &mut [Fp], c: Fp, src: &[Fp]) {
    // `c` is often secret; the temporary table would otherwise stay in dead stack wherever the
    // dispatch call forces it to memory (x86_64).
    let mut t = MulTab::new(c);
    axpy_tab(dst, &t, src);
    t.zeroize();
}

/// `d_k[j] += c_k * src[j]` for three prepared multipliers sharing one source.
#[inline]
pub fn axpy3_tab(d0: &mut [Fp], d1: &mut [Fp], d2: &mut [Fp], t: [&MulTab; 3], src: &[Fp]) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::madd3(d0, d1, d2, t, src)
    }
    #[cfg(target_arch = "x86_64")]
    {
        match x86_level() {
            #[cfg(any(feature = "std", target_feature = "avx2"))]
            1 => unsafe { avx2::madd3(d0, d1, d2, t, src) },
            _ => {
                axpy_tab(d0, t[0], src);
                axpy_tab(d1, t[1], src);
                axpy_tab(d2, t[2], src);
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        portable::madd(d0, t[0], src);
        portable::madd(d1, t[1], src);
        portable::madd(d2, t[2], src);
    }
}

/// `dst[j] = c * src[j]` for the prepared multiplier `t`.
#[inline]
pub fn mul_tab(dst: &mut [Fp], t: &MulTab, src: &[Fp]) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::mul(dst, t, src)
    }
    #[cfg(target_arch = "x86_64")]
    {
        match x86_level() {
            #[cfg(any(feature = "std", all(target_feature = "avx2", target_feature = "gfni")))]
            2 => unsafe { gfni::mul(dst, t, src) },
            #[cfg(any(feature = "std", target_feature = "avx2"))]
            1 => unsafe { avx2::mul(dst, t, src) },
            _ => portable::mul(dst, t, src),
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        portable::mul(dst, t, src)
    }
}

/// `dst[j] = c * dst[j]` in place.
#[inline]
pub fn scale_in_place(dst: &mut [Fp], c: Fp) {
    let mut t = MulTab::new(c);
    // `mul_tab` reads each source vector before it writes the same positions, except the
    // overlapping tail, which it computes first; in place the tail would be read after being
    // written, so scale in chunks through a small buffer instead.
    let mut buf = [Fp::ZERO; 64];
    for chunk in dst.chunks_mut(64) {
        let n = chunk.len();
        buf[..n].copy_from_slice(chunk);
        mul_tab(chunk, &t, &buf[..n]);
    }
    crate::field::zeroize_fp(&mut buf);
    t.zeroize();
}

/// Dot product `sum_j a[j] * b[j]`.
#[inline]
pub fn dot_fp(a: &[Fp], b: &[Fp]) -> Fp {
    #[cfg(target_arch = "aarch64")]
    {
        neon::dot(a, b)
    }
    #[cfg(target_arch = "x86_64")]
    {
        match x86_level() {
            #[cfg(any(feature = "std", all(target_feature = "avx2", target_feature = "gfni")))]
            2 => unsafe { gfni::dot(a, b) },
            _ => portable::dot(a, b),
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        portable::dot(a, b)
    }
}

/// `dst[j] ^= src[j]` (field addition).
#[inline]
pub fn add_into(dst: &mut [Fp], src: &[Fp]) {
    assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

/// `or_i (a[i] & m[i])` over bytes (one-hot extraction with a 0x00/0xFF mask vector).
#[inline]
pub fn and_or(a: &[Fp], m: &[u8]) -> u8 {
    let a = Fp::slice_as_bytes(a);
    #[cfg(target_arch = "aarch64")]
    {
        neon::and_or(a, m)
    }
    #[cfg(target_arch = "x86_64")]
    {
        match x86_level() {
            #[cfg(any(feature = "std", target_feature = "avx2"))]
            1 | 2 => unsafe { avx2::and_or(a, m) },
            _ => a.iter().zip(m).fold(0u8, |acc, (&x, &y)| acc | (x & y)),
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        a.iter().zip(m).fold(0u8, |acc, (&x, &y)| acc | (x & y))
    }
}

/// OR of all bytes (0 iff every element is zero).
#[inline]
pub fn or_all(x: &[Fp]) -> u8 {
    Fp::slice_as_bytes(x).iter().fold(0u8, |a, &b| a | b)
}

/// Row elimination `dst[j] -= factor * piv[j]` (equal to `axpy` in characteristic 2).
#[inline]
pub fn ct_row_elim(dst: &mut [Fp], factor: Fp, piv: &[Fp]) {
    axpy(dst, factor, piv)
}

/// Fused elimination + pivot-row writeback: `dst[j] = select(piv[j], dst[j] - f * piv[j], pm)`.
#[inline]
pub fn ct_elim_or_write(dst: &mut [Fp], eff_factor: Fp, piv: &[Fp], pm: u8) {
    axpy(dst, eff_factor, piv);
    ct_select_into(dst, piv, pm);
}

/// `dst` (`cols x rows`, row stride `ds`) = transpose of `src` (`rows x cols`, row stride `ss`).
/// 8 x 8 tiles with a 3-round SWAR transpose of eight `u64`, scalar edges. Only the shape (public)
/// decides the memory accesses.
pub fn transpose(src: &[Fp], rows: usize, cols: usize, ss: usize, dst: &mut [Fp], ds: usize) {
    if rows == 0 || cols == 0 {
        return;
    }
    assert!((rows - 1) * ss + cols <= src.len() && (cols - 1) * ds + rows <= dst.len());
    let (s, d) = (Fp::slice_as_bytes(src), Fp::slice_as_bytes_mut(dst));
    let ld64 = |b: &[u8], i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let (r8, c8) = (rows & !7, cols & !7);
    for r0 in (0..r8).step_by(8) {
        for c0 in (0..c8).step_by(8) {
            let mut w = [0u64; 8];
            for (i, wi) in w.iter_mut().enumerate() {
                *wi = ld64(s, (r0 + i) * ss + c0);
            }
            for i in 0..4 {
                let t = ((w[i] >> 32) ^ w[i + 4]) & 0x0000_0000_FFFF_FFFF;
                w[i] ^= t << 32;
                w[i + 4] ^= t;
            }
            for i in [0usize, 1, 4, 5] {
                let t = ((w[i] >> 16) ^ w[i + 2]) & 0x0000_FFFF_0000_FFFF;
                w[i] ^= t << 16;
                w[i + 2] ^= t;
            }
            for i in [0usize, 2, 4, 6] {
                let t = ((w[i] >> 8) ^ w[i + 1]) & 0x00FF_00FF_00FF_00FF;
                w[i] ^= t << 8;
                w[i + 1] ^= t;
            }
            for (i, &wi) in w.iter().enumerate() {
                let o = (c0 + i) * ds + r0;
                d[o..o + 8].copy_from_slice(&wi.to_le_bytes());
            }
        }
    }
    for r in 0..rows {
        let cs = if r < r8 { c8 } else { 0 };
        for c in cs..cols {
            d[c * ds + r] = s[r * ss + c];
        }
    }
}

#[inline]
pub fn ct_cswap_slice(a: &mut [Fp], b: &mut [Fp], mask: u8) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::ct_cswap_slice(a, b, mask)
    }
    #[cfg(target_arch = "x86_64")]
    {
        match x86_level() {
            #[cfg(any(feature = "std", target_feature = "avx2"))]
            1 | 2 => unsafe { avx2::ct_cswap_slice(a, b, mask) },
            _ => ct_cswap_slice_scalar(a, b, mask),
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        ct_cswap_slice_scalar(a, b, mask)
    }
}

#[inline]
pub fn ct_select_into(dst: &mut [Fp], if_true: &[Fp], mask: u8) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::ct_select_into(dst, if_true, mask)
    }
    #[cfg(target_arch = "x86_64")]
    {
        match x86_level() {
            #[cfg(any(feature = "std", target_feature = "avx2"))]
            1 | 2 => unsafe { avx2::ct_select_into(dst, if_true, mask) },
            _ => ct_select_into_scalar(dst, if_true, mask),
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        ct_select_into_scalar(dst, if_true, mask)
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn stream(tag: &[u8], len: usize) -> Vec<Fp> {
        let mut xof = crate::xof::Shake256::new();
        xof.update(tag);
        let mut v = vec![Fp::ZERO; len];
        xof.squeeze_fp(&mut v);
        v
    }

    /// Every product of every multiplier through the prepared tables (`axpy`, `mul`).
    #[test]
    fn test_tables_and_products_exhaustive() {
        let all: Vec<Fp> = (0..=255u8).map(Fp::new).collect();
        for c in 0..=255u8 {
            let fc = Fp::new(c);
            let t = MulTab::new(fc);
            assert_eq!(t.scalar(), fc);
            let expect: Vec<Fp> = all.iter().map(|&s| fc * s).collect();
            let mut d = vec![Fp::ZERO; 256];
            axpy_tab(&mut d, &t, &all);
            assert_eq!(d, expect, "axpy c = {c}");
            let mut d = vec![Fp::new(0x5A); 256];
            mul_tab(&mut d, &t, &all);
            assert_eq!(d, expect, "mul c = {c}");
            let mut d = all.clone();
            scale_in_place(&mut d, fc);
            assert_eq!(d, expect, "scale c = {c}");
        }
    }

    /// Bit-exact differential check of every kernel against the scalar reference over every
    /// length up to 300 (all vector tails) and extreme values.
    #[test]
    fn test_simd_bit_exact_against_scalar() {
        let a_all = stream(b"simd-a", 300);
        let b_all = stream(b"simd-b", 300);
        let c_all = stream(b"simd-c", 300);
        for len in 0..=300usize {
            let (a, b) = (&a_all[..len], &b_all[..len]);
            assert_eq!(dot_fp(a, b), dot_fp_scalar(a, b), "dot len={len}");
            let ff = vec![Fp::new(0xFF); len];
            assert_eq!(dot_fp(&ff, &ff), dot_fp_scalar(&ff, &ff), "dot 0xFF len={len}");
            for c in [0u8, 1, 2, 0x53, 0xFF] {
                let fc = Fp::new(c);
                let mut d1 = c_all[..len].to_vec();
                let mut d2 = d1.clone();
                axpy(&mut d1, fc, a);
                axpy_scalar(&mut d2, fc, a);
                assert_eq!(d1, d2, "axpy len={len} c={c}");
                let (mut e0, mut e1, mut e2) = (c_all[..len].to_vec(), b.to_vec(), a.to_vec());
                let (mut f0, mut f1, mut f2) = (e0.clone(), e1.clone(), e2.clone());
                let t = [MulTab::new(fc), MulTab::new(Fp::new(c ^ 0x11)), MulTab::new(Fp::new(c.wrapping_add(7)))];
                axpy3_tab(&mut e0, &mut e1, &mut e2, [&t[0], &t[1], &t[2]], a);
                axpy_scalar(&mut f0, t[0].scalar(), a);
                axpy_scalar(&mut f1, t[1].scalar(), a);
                axpy_scalar(&mut f2, t[2].scalar(), a);
                assert_eq!((e0, e1, e2), (f0, f1, f2), "axpy3 len={len} c={c}");
            }
            for &pm in &[0x00u8, 0xFF] {
                let f = Fp::new(0xA7);
                let mut d1 = c_all[..len].to_vec();
                let mut d2 = d1.clone();
                ct_elim_or_write(&mut d1, f, b, pm);
                ct_elim_or_write_scalar(&mut d2, f, b, pm);
                assert_eq!(d1, d2);
                let (mut a1, mut b1) = (a.to_vec(), b.to_vec());
                let (mut a2, mut b2) = (a.to_vec(), b.to_vec());
                ct_cswap_slice(&mut a1, &mut b1, pm);
                ct_cswap_slice_scalar(&mut a2, &mut b2, pm);
                assert_eq!((a1, b1), (a2, b2));
                let mut s1 = a.to_vec();
                let mut s2 = a.to_vec();
                ct_select_into(&mut s1, b, pm);
                ct_select_into_scalar(&mut s2, b, pm);
                assert_eq!(s1, s2);
            }
            let m: Vec<u8> = (0..len).map(|i| if i % 7 == 3 { 0xFF } else { 0 }).collect();
            let expect = a.iter().zip(&m).fold(0u8, |acc, (x, &y)| acc | (x.value() & y));
            assert_eq!(and_or(a, &m), expect, "and_or len={len}");
        }
    }

    /// The portable SWAR kernels are the fallback on every target without NEON or AVX2 (and
    /// the Cortex-M build); test them directly on every host.
    #[test]
    fn test_portable_backend_bit_exact() {
        let a_all = stream(b"port-a", 200);
        let b_all = stream(b"port-b", 200);
        for len in 0..=200usize {
            let (a, b) = (&a_all[..len], &b_all[..len]);
            assert_eq!(portable::dot(a, b), dot_fp_scalar(a, b), "dot len={len}");
            for c in [0u8, 1, 2, 0x80, 0xFF, 0x1B] {
                let t = MulTab::new(Fp::new(c));
                let mut d1 = b.to_vec();
                let mut d2 = b.to_vec();
                portable::madd(&mut d1, &t, a);
                axpy_scalar(&mut d2, Fp::new(c), a);
                assert_eq!(d1, d2, "madd len={len} c={c}");
                let mut d3 = b.to_vec();
                portable::mul(&mut d3, &t, a);
                let expect: Vec<Fp> = a.iter().map(|&x| Fp::new(c) * x).collect();
                assert_eq!(d3, expect, "mul len={len} c={c}");
            }
        }
    }

    #[test]
    fn test_transpose() {
        for (rows, cols) in [(1usize, 1usize), (3, 17), (8, 8), (16, 16), (17, 33), (52, 104), (40, 156)] {
            let src = stream(b"transpose", rows * cols);
            let mut dst = vec![Fp::ZERO; rows * cols];
            transpose(&src, rows, cols, cols, &mut dst, rows);
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(dst[c * rows + r], src[r * cols + c]);
                }
            }
        }
    }

    #[test]
    #[should_panic]
    fn test_simd_mismatched_lengths_panics_safely() {
        let mut a = vec![Fp::ONE; 32];
        let mut b = vec![Fp::ONE; 16];
        ct_cswap_slice(&mut a, &mut b, 0xFF);
    }
}
