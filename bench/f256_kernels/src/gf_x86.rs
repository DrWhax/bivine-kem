//! x86_64 backends of `gf::GfOps`: PSHUFB split-nibble tables on AVX2 (`Avx2`) and
//! `vgf2p8mulb` (`Gfni`). Callers enter through `#[target_feature]` functions so that the
//! `#[inline(always)]` kernels inline with the right features.
//!
//! Tails: a slice of at least 32 bytes ends with one overlapping 32-byte vector computed from
//! the original destination before the main loop (so the overlap is written twice with the
//! same value), 16..32 bytes use two overlapping 16-byte vectors, and shorter slices use the
//! scalar constant-time multiply. No stack bounce buffer, no `memcpy`, no byte loop over a
//! vector, no `vzeroupper` in the hot path (the cause of the slow GFNI Gauss-Jordan rows in
//! `x86.rs`; see `gj_pad` there).

use core::arch::x86_64::*;

use crate::gf::{GfOps, mul_ct};

/// Index of the lowest set bit of `k` for `k = 1..16` (entry 0 unused).
const LOWEST_BIT: [u8; 16] = [0, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0];

pub struct Avx2;
pub struct Gfni;

#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn ld32(p: *const u8) -> __m256i {
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn st32(p: *mut u8, v: __m256i) {
    unsafe { _mm256_storeu_si256(p as *mut __m256i, v) }
}
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn ld16(p: *const u8) -> __m128i {
    unsafe { _mm_loadu_si128(p as *const __m128i) }
}
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn st16(p: *mut u8, v: __m128i) {
    unsafe { _mm_storeu_si128(p as *mut __m128i, v) }
}

/// `dst ^= f(src)` (or `dst = f(src)` if `!ACC`) over any length with the overlap tails.
/// `f32`/`f16` are the 32- and 16-byte products; `c` is the multiplier for short slices.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn apply<const ACC: bool>(
    dst: &mut [u8],
    src: &[u8],
    c: u8,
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
                let p = mul_ct(c, s);
                *d = if ACC { *d ^ p } else { p };
            }
        }
    }
}

/// `or_i (a[i] & m[i])`.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn and_or_avx2(a: &[u8], m: &[u8]) -> u8 {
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

/// 16 x 16 byte transpose of sixteen registers (row i in `r[i]`; column j out in `[j]`):
/// unpack bytes, words, dwords, qwords (SSE2).
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn transpose16(r: [__m128i; 16]) -> [__m128i; 16] {
    // a[2i] u16[k] = column k, a[2i+1] u16[k] = column 8+k, of rows 2i, 2i+1
    let mut a = [_mm_setzero_si128(); 16];
    for i in 0..8 {
        a[2 * i] = _mm_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
        a[2 * i + 1] = _mm_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
    }
    // b[4i+q] u32[k] = column 4q+k of rows 4i..4i+4
    let mut b = [_mm_setzero_si128(); 16];
    for i in 0..4 {
        for h in 0..2 {
            let (x, y) = (a[2 * (2 * i) + h], a[2 * (2 * i + 1) + h]);
            b[4 * i + 2 * h] = _mm_unpacklo_epi16(x, y);
            b[4 * i + 2 * h + 1] = _mm_unpackhi_epi16(x, y);
        }
    }
    // c[8j+p] u64[k] = column 2p+k of rows 8j..8j+8
    let mut c = [_mm_setzero_si128(); 16];
    for j in 0..2 {
        for q in 0..4 {
            let (x, y) = (b[4 * (2 * j) + q], b[4 * (2 * j + 1) + q]);
            c[8 * j + 2 * q] = _mm_unpacklo_epi32(x, y);
            c[8 * j + 2 * q + 1] = _mm_unpackhi_epi32(x, y);
        }
    }
    let mut out = [_mm_setzero_si128(); 16];
    for p in 0..8 {
        out[2 * p] = _mm_unpacklo_epi64(c[p], c[8 + p]);
        out[2 * p + 1] = _mm_unpackhi_epi64(c[p], c[8 + p]);
    }
    out
}

#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn tile16(src: *const u8, ss: usize, dst: *mut u8, ds: usize) {
    unsafe {
        let r: [__m128i; 16] = core::array::from_fn(|i| ld16(src.add(i * ss)));
        let t = transpose16(r);
        for (j, &v) in t.iter().enumerate() {
            st16(dst.add(j * ds), v);
        }
    }
}

// ---------------------------------------------------------------- PSHUFB
/// Nibble tables of `c` (`lo[k] = c*k`, `hi[k] = c*(k<<4)`), both 128-bit lanes equal, built
/// with a vector xtime chain and compare masks (no data-dependent memory access or branch).
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn nibble_tables(c: u8) -> (__m256i, __m256i) {
    let k = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let z = _mm_setzero_si128();
    let poly = _mm_set1_epi8(0x1B);
    let mut v = _mm_set1_epi8(c as i8);
    let (mut lo, mut hi) = (z, z);
    for i in 0..8 {
        let bit = _mm_set1_epi8(1 << (i & 3));
        let sel = _mm_cmpeq_epi8(_mm_and_si128(k, bit), bit);
        let term = _mm_and_si128(sel, v);
        if i < 4 {
            lo = _mm_xor_si128(lo, term);
        } else {
            hi = _mm_xor_si128(hi, term);
        }
        // v *= x: add doubles each byte, the sign mask selects the reduction
        v = _mm_xor_si128(_mm_add_epi8(v, v), _mm_and_si128(_mm_cmpgt_epi8(z, v), poly));
    }
    (_mm256_broadcastsi128_si256(lo), _mm256_broadcastsi128_si256(hi))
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

#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn tab_c(t: (__m256i, __m256i)) -> u8 {
    _mm_extract_epi8::<1>(_mm256_castsi256_si128(t.0)) as u8
}

impl GfOps for Avx2 {
    const NAME: &'static str = "AVX2 PSHUFB";
    const NATIVE_VV: bool = false;
    type Tab = (__m256i, __m256i);

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    unsafe fn tab(c: u8) -> Self::Tab {
        unsafe { nibble_tables(c) }
    }

    /// Sixteen multipliers at once: `c * x^b` for all sixteen in one vector xtime chain, the
    /// sixteen products `c * k` (k = 0..16) as XORs of those, then a 16 x 16 transpose turns
    /// "product k of every multiplier" into "the table of each multiplier".
    #[inline(always)]
    #[target_feature(enable = "avx2")]
    unsafe fn tabs(cs: &[u8], out: &mut [Self::Tab]) {
        let len = cs.len().min(out.len());
        let mut j = 0;
        unsafe {
            let z = _mm_setzero_si128();
            let poly = _mm_set1_epi8(0x1B);
            while j + 16 <= len {
                let mut v = [z; 8];
                v[0] = ld16(cs.as_ptr().add(j));
                for b in 1..8 {
                    let p = v[b - 1];
                    v[b] = _mm_xor_si128(_mm_add_epi8(p, p), _mm_and_si128(_mm_cmpgt_epi8(z, p), poly));
                }
                let (mut lo, mut hi) = ([z; 16], [z; 16]);
                for k in 1usize..16 {
                    #[allow(clippy::manual_isolate_lowest_one)] // older toolchains lack the method
                    let low = k & k.wrapping_neg(); // lowest set bit of k
                    // index of that bit, from a table at the public counter `k` (`trailing_zeros` is
                    // TZCNT/BSF, which is not on Intel's DOIT list, when LLVM does not unroll the loop)
                    let bit = LOWEST_BIT[k] as usize;
                    lo[k] = _mm_xor_si128(lo[k ^ low], v[bit]);
                    hi[k] = _mm_xor_si128(hi[k ^ low], v[bit + 4]);
                }
                let (tl, th) = (transpose16(lo), transpose16(hi));
                for l in 0..16 {
                    out[j + l] = (_mm256_broadcastsi128_si256(tl[l]), _mm256_broadcastsi128_si256(th[l]));
                }
                j += 16;
            }
            while j < len {
                out[j] = nibble_tables(cs[j]);
                j += 1;
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    unsafe fn madd(dst: &mut [u8], t: Self::Tab, src: &[u8]) {
        unsafe { apply::<true>(dst, src, tab_c(t), |s| pshufb32(s, t), |s| pshufb16(s, t)) }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    unsafe fn madd3(d0: &mut [u8], d1: &mut [u8], d2: &mut [u8], t: [Self::Tab; 3], src: &[u8]) {
        let len = src.len();
        assert!(d0.len() == len && d1.len() == len && d2.len() == len);
        if len < 32 {
            unsafe {
                Self::madd(d0, t[0], src);
                Self::madd(d1, t[1], src);
                Self::madd(d2, t[2], src);
            }
            return;
        }
        unsafe {
            let m = _mm256_set1_epi8(0x0F);
            let (p0, p1, p2, sp) = (d0.as_mut_ptr(), d1.as_mut_ptr(), d2.as_mut_ptr(), src.as_ptr());
            let prod = |tt: (__m256i, __m256i), lo: __m256i, hi: __m256i| {
                _mm256_xor_si256(_mm256_shuffle_epi8(tt.0, lo), _mm256_shuffle_epi8(tt.1, hi))
            };
            let split = |s: __m256i| (_mm256_and_si256(s, m), _mm256_and_si256(_mm256_srli_epi16::<4>(s), m));
            let last = len - 32;
            let (ll, hl) = split(ld32(sp.add(last)));
            let r0 = _mm256_xor_si256(ld32(p0.add(last)), prod(t[0], ll, hl));
            let r1 = _mm256_xor_si256(ld32(p1.add(last)), prod(t[1], ll, hl));
            let r2 = _mm256_xor_si256(ld32(p2.add(last)), prod(t[2], ll, hl));
            let mut i = 0;
            while i + 32 <= len {
                let (lo, hi) = split(ld32(sp.add(i)));
                st32(p0.add(i), _mm256_xor_si256(ld32(p0.add(i)), prod(t[0], lo, hi)));
                st32(p1.add(i), _mm256_xor_si256(ld32(p1.add(i)), prod(t[1], lo, hi)));
                st32(p2.add(i), _mm256_xor_si256(ld32(p2.add(i)), prod(t[2], lo, hi)));
                i += 32;
            }
            st32(p0.add(last), r0);
            st32(p1.add(last), r1);
            st32(p2.add(last), r2);
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    unsafe fn mul(dst: &mut [u8], t: Self::Tab, src: &[u8]) {
        unsafe { apply::<false>(dst, src, tab_c(t), |s| pshufb32(s, t), |s| pshufb16(s, t)) }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose(src: &[u8], rows: usize, cols: usize, ss: usize, dst: &mut [u8], ds: usize) {
        unsafe { crate::gf::transpose_tiled(src, rows, cols, ss, dst, ds, |s, ss, d, ds| tile16(s, ss, d, ds)) }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2")]
    unsafe fn and_or(a: &[u8], m: &[u8]) -> u8 {
        unsafe { and_or_avx2(a, m) }
    }
}

// ---------------------------------------------------------------- GFNI
// `--cfg f256_emulate_gfni` (correctness checks only, e.g. under QEMU, which has no GFNI):
// the two multiply intrinsics become a byte-wise mul_ct, the backend is compiled for AVX2 only
// (with `gfni` enabled LLVM also uses vgf2p8affineqb for byte shifts), and e2e selects it on
// any AVX2 CPU, so everything else in it (tails, masked dot3, solver, decaps) runs.
#[cfg(not(f256_emulate_gfni))]
use core::arch::x86_64::{_mm_gf2p8mul_epi8, _mm256_gf2p8mul_epi8};

#[cfg(f256_emulate_gfni)]
#[inline(always)]
unsafe fn _mm256_gf2p8mul_epi8(a: __m256i, b: __m256i) -> __m256i {
    let (x, y) = unsafe { (core::mem::transmute::<__m256i, [u8; 32]>(a), core::mem::transmute::<__m256i, [u8; 32]>(b)) };
    unsafe { core::mem::transmute(core::array::from_fn::<u8, 32, _>(|i| crate::gf::mul_ct(x[i], y[i]))) }
}

#[cfg(f256_emulate_gfni)]
#[inline(always)]
unsafe fn _mm_gf2p8mul_epi8(a: __m128i, b: __m128i) -> __m128i {
    let (x, y) = unsafe { (core::mem::transmute::<__m128i, [u8; 16]>(a), core::mem::transmute::<__m128i, [u8; 16]>(b)) };
    unsafe { core::mem::transmute(core::array::from_fn::<u8, 16, _>(|i| crate::gf::mul_ct(x[i], y[i]))) }
}

impl GfOps for Gfni {
    const NAME: &'static str = "GFNI";
    const NATIVE_VV: bool = true;
    type Tab = __m256i;

    #[inline(always)]
    #[cfg_attr(not(f256_emulate_gfni), target_feature(enable = "avx2,gfni"))]
    #[cfg_attr(f256_emulate_gfni, target_feature(enable = "avx2"))]
    unsafe fn tab(c: u8) -> __m256i {
        _mm256_set1_epi8(c as i8)
    }

    #[inline(always)]
    #[cfg_attr(not(f256_emulate_gfni), target_feature(enable = "avx2,gfni"))]
    #[cfg_attr(f256_emulate_gfni, target_feature(enable = "avx2"))]
    unsafe fn tabs(cs: &[u8], out: &mut [__m256i]) {
        for (o, &c) in out.iter_mut().zip(cs) {
            *o = _mm256_set1_epi8(c as i8);
        }
    }

    #[inline(always)]
    #[cfg_attr(not(f256_emulate_gfni), target_feature(enable = "avx2,gfni"))]
    #[cfg_attr(f256_emulate_gfni, target_feature(enable = "avx2"))]
    unsafe fn madd(dst: &mut [u8], t: __m256i, src: &[u8]) {
        unsafe {
            let c = _mm256_castsi256_si128(t);
            apply::<true>(dst, src, _mm_cvtsi128_si32(c) as u8, |s| _mm256_gf2p8mul_epi8(s, t), |s| _mm_gf2p8mul_epi8(s, c))
        }
    }

    #[inline(always)]
    #[cfg_attr(not(f256_emulate_gfni), target_feature(enable = "avx2,gfni"))]
    #[cfg_attr(f256_emulate_gfni, target_feature(enable = "avx2"))]
    unsafe fn madd3(d0: &mut [u8], d1: &mut [u8], d2: &mut [u8], t: [__m256i; 3], src: &[u8]) {
        unsafe {
            Self::madd(d0, t[0], src);
            Self::madd(d1, t[1], src);
            Self::madd(d2, t[2], src);
        }
    }

    #[inline(always)]
    #[cfg_attr(not(f256_emulate_gfni), target_feature(enable = "avx2,gfni"))]
    #[cfg_attr(f256_emulate_gfni, target_feature(enable = "avx2"))]
    unsafe fn mul(dst: &mut [u8], t: __m256i, src: &[u8]) {
        unsafe {
            let c = _mm256_castsi256_si128(t);
            apply::<false>(dst, src, _mm_cvtsi128_si32(c) as u8, |s| _mm256_gf2p8mul_epi8(s, t), |s| _mm_gf2p8mul_epi8(s, c))
        }
    }

    #[inline(always)]
    #[cfg_attr(not(f256_emulate_gfni), target_feature(enable = "avx2,gfni"))]
    #[cfg_attr(f256_emulate_gfni, target_feature(enable = "avx2"))]
    unsafe fn dot3(a: &[u8], b0: &[u8], b1: &[u8], b2: &[u8]) -> [u8; 3] {
        let len = a.len();
        assert!(b0.len() == len && b1.len() == len && b2.len() == len);
        if len < 32 {
            let mut r = [0u8; 3];
            for j in 0..len {
                r[0] ^= mul_ct(a[j], b0[j]);
                r[1] ^= mul_ct(a[j], b1[j]);
                r[2] ^= mul_ct(a[j], b2[j]);
            }
            return r;
        }
        unsafe {
            let bs = [b0.as_ptr(), b1.as_ptr(), b2.as_ptr()];
            let mut acc = [_mm256_setzero_si256(); 3];
            let mut i = 0;
            while i + 32 <= len {
                let va = ld32(a.as_ptr().add(i));
                for k in 0..3 {
                    acc[k] = _mm256_xor_si256(acc[k], _mm256_gf2p8mul_epi8(va, ld32(bs[k].add(i))));
                }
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
                let va = _mm256_and_si256(ld32(a.as_ptr().add(off)), keep);
                for k in 0..3 {
                    acc[k] = _mm256_xor_si256(acc[k], _mm256_gf2p8mul_epi8(va, ld32(bs[k].add(off))));
                }
            }
            let mut r = [0u8; 3];
            for k in 0..3 {
                let x = _mm_xor_si128(_mm256_castsi256_si128(acc[k]), _mm256_extracti128_si256::<1>(acc[k]));
                let x = _mm_xor_si128(x, _mm_srli_si128::<8>(x));
                let x = _mm_xor_si128(x, _mm_srli_si128::<4>(x));
                let x = _mm_xor_si128(x, _mm_srli_si128::<2>(x));
                let x = _mm_xor_si128(x, _mm_srli_si128::<1>(x));
                r[k] = _mm_cvtsi128_si32(x) as u8;
            }
            r
        }
    }

    #[inline(always)]
    #[cfg_attr(not(f256_emulate_gfni), target_feature(enable = "avx2,gfni"))]
    #[cfg_attr(f256_emulate_gfni, target_feature(enable = "avx2"))]
    unsafe fn transpose(src: &[u8], rows: usize, cols: usize, ss: usize, dst: &mut [u8], ds: usize) {
        unsafe { crate::gf::transpose_tiled(src, rows, cols, ss, dst, ds, |s, ss, d, ds| tile16(s, ss, d, ds)) }
    }

    #[inline(always)]
    #[cfg_attr(not(f256_emulate_gfni), target_feature(enable = "avx2,gfni"))]
    #[cfg_attr(f256_emulate_gfni, target_feature(enable = "avx2"))]
    unsafe fn and_or(a: &[u8], m: &[u8]) -> u8 {
        unsafe { and_or_avx2(a, m) }
    }
}
