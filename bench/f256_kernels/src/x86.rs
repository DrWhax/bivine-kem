//! x86_64 kernels for condition 4 of `analysis/f256_evaluation.md` (platforms without
//! carry-less multiply). See `condition4.md` for the design and the results.
//!
//! F_251 (copies of `crates/bivine-kem/src/simd.rs` and `field.rs`):
//!   axpy_u32  dst_u32[j] += c * src[j]       portable scalar | AVX2 `_mm256_mullo_epi32`, 8 lanes (LLVM emits `vpmaddwd`: operands < 2^16)
//!   row_elim  dst[j] = dst[j] - f * piv[j]   portable scalar | AVX2 u16 Barrett, 16 lanes
//!   dot       sum a[j] * b[j] mod 251        portable scalar | AVX2 `vpmaddwd`
//!   reduce    u32 -> u8 Barrett, scalar as in kem.rs
//! GF(2^8) mod 0x11B:
//!   axpy      dst[j] ^= c * src[j]           portable SWAR (cortex_m3/) | PSHUFB split-nibble
//!             tables, SSSE3 (16 B) and AVX2 (32 B) | GFNI `vgf2p8mulb` (VEX, 32 B)
//!   dot       xor_j a[j] * b[j]              portable bit-sliced (cortex_m3/) | AVX2
//!             shift-and-xor (8 Horner steps per byte, no GFNI) | GFNI `vgf2p8mulb`
//!
//! Constant time: no branch or memory index depends on field data. The PSHUFB table index is a
//! register shuffle (`pshufb` permutes the bytes of a register), not a memory load; the two
//! tables for a coefficient are built with compare/AND/XOR masks from c*x^i. Gauss-Jordan row
//! elimination over GF(2^8) is the axpy kernel (subtraction is XOR).
//!
//! The GFNI kernels run only if `is_x86_feature_detected!("gfni")` and AVX2 hold; setting
//! `F256_NO_GFNI=1` hides GFNI to exercise the dispatch of a CPU without it. The PSHUFB rows
//! are measured on every CPU and are the "x86 without GFNI" figures.

use core::arch::x86_64::*;
use std::hint::black_box;

use crate::{Rng, bench, f251_from_u32, f251_reduce_u32_scalar, gf_mul_ref, sampling_costs};
use f256_cm3::gf256 as cm3_gf;

/// Kernel calls per timed closure call in the hot-cache table. The kernels are inlined into a
/// closure compiled with their target features, so the only call is the closure call itself.
const REPS: usize = 8;

#[derive(Clone, Copy)]
struct Cpu {
    ssse3: bool,
    avx2: bool,
    gfni: bool,
    pclmul: bool,
    avx512bw: bool,
    gfni_hidden: bool,
}

impl Cpu {
    fn detect() -> Self {
        let gfni = is_x86_feature_detected!("gfni");
        let hide = std::env::var_os("F256_NO_GFNI").is_some();
        Cpu {
            ssse3: is_x86_feature_detected!("ssse3"),
            avx2: is_x86_feature_detected!("avx2"),
            gfni: gfni && !hide,
            pclmul: is_x86_feature_detected!("pclmulqdq"),
            avx512bw: is_x86_feature_detected!("avx512bw"),
            gfni_hidden: gfni && hide,
        }
    }
    /// GFNI kernels here use VEX-encoded 256-bit `vgf2p8mulb`, which needs AVX as well.
    fn gfni_avx2(&self) -> bool {
        self.gfni && self.avx2
    }
}

fn yes(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn cpu_model() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|m| m.trim().to_string())
        })
        .or_else(|| {
            // macOS (Rosetta 2)
            let out = std::process::Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]).output().ok()?;
            out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
        })
        .unwrap_or_else(|| "unknown (no /proc/cpuinfo)".to_string())
}

/// CPU model and the features that select the paths (for the e2e header).
pub(crate) fn cpu_line() -> String {
    let cpu = Cpu::detect();
    format!(
        "{} | x86_64: SSSE3 {}, AVX2 {}, GFNI {}{}, PCLMULQDQ {}, AVX-512BW {}",
        cpu_model(),
        yes(cpu.ssse3),
        yes(cpu.avx2),
        yes(cpu.gfni),
        if cpu.gfni_hidden { " (present, hidden by F256_NO_GFNI)" } else { "" },
        yes(cpu.pclmul),
        yes(cpu.avx512bw)
    )
}

// ---------------------------------------------------------------- F_251 portable (simd.rs scalar refs)
#[inline(always)]
fn f251_csub(a: u32) -> u32 {
    let d = a.wrapping_sub(251);
    d.wrapping_add(251 & 0u32.wrapping_sub(d >> 31))
}

/// `Fp::from_u64` on a 64-bit target.
#[inline(always)]
fn f251_from_u64(x: u64) -> u8 {
    let lo = f251_from_u32(x as u32) as u32;
    let hi = f251_from_u32((x >> 32) as u32) as u32;
    f251_from_u32(lo + hi * 123)
}

/// `axpy_u32_scalar` (the x86 path without AVX2; LLVM may auto-vectorize it to SSE2).
#[inline(always)]
fn f251_axpy_u32_scalar(dst: &mut [u32], coeff: u8, src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    let c = coeff as u32;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = d.wrapping_add(c * s as u32);
    }
}

/// `ct_row_elim_scalar`: `dst[j] -= f * piv[j]` through `Fp` multiply and subtract, with
/// `f = -neg_f` (the benchmark passes the negated factor, as the NEON and AVX2 kernels take it).
#[inline(always)]
fn f251_row_elim_scalar(dst: &mut [u8], neg_f: u8, piv: &[u8]) {
    assert_eq!(dst.len(), piv.len());
    let f = f251_csub(251 - neg_f as u32);
    for (d, &p) in dst.iter_mut().zip(piv) {
        let m = f251_from_u32(f * p as u32) as u32;
        *d = f251_csub(*d as u32 + 251 - m) as u8;
    }
}

/// `dot_fp_scalar`: u64 accumulation of 32-bit products, `Fp::from_u64` at the end.
#[inline(always)]
fn f251_dot_scalar(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    let mut acc = 0u64;
    for (&x, &y) in a.iter().zip(b) {
        acc += (x as u32 * y as u32) as u64;
    }
    f251_from_u64(acc)
}

// ---------------------------------------------------------------- F_251 AVX2 (copied from simd.rs)
/// `barrett_u16x16_mod251`: exact `s mod 251` for `s <= 62750` (Lean `barrett_u16_exact`).
#[inline(always)]
#[target_feature(enable = "avx2")]
fn barrett_u16x16_mod251(s: __m256i) -> __m256i {
    let v261 = _mm256_set1_epi16(261);
    let v251 = _mm256_set1_epi16(251);
    let q = _mm256_mulhi_epu16(s, v261);
    let r = _mm256_sub_epi16(s, _mm256_mullo_epi16(q, v251));
    let ge = _mm256_cmpeq_epi16(_mm256_max_epu16(r, v251), r);
    _mm256_sub_epi16(r, _mm256_and_si256(ge, v251))
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn f251_axpy_u32_avx2(dst: &mut [u32], coeff: u8, src: &[u8]) {
    let len = dst.len();
    assert_eq!(len, src.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    let vc = _mm256_set1_epi32(coeff as i32);
    while i + 8 <= len {
        // SAFETY: i + 8 <= len bounds the 8-byte load and the 32-byte load/store.
        unsafe {
            let s32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(sp.add(i) as *const __m128i));
            let prod = _mm256_mullo_epi32(s32, vc);
            let d32 = _mm256_loadu_si256(dp.add(i) as *const __m256i);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, _mm256_add_epi32(d32, prod));
        }
        i += 8;
    }
    let c = coeff as u32;
    while i < len {
        dst[i] = dst[i].wrapping_add(c * src[i] as u32);
        i += 1;
    }
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn f251_row_elim_avx2(dst: &mut [u8], neg_f: u8, piv: &[u8]) {
    let len = dst.len();
    assert_eq!(len, piv.len());
    let dp = dst.as_mut_ptr();
    let pp = piv.as_ptr();
    let mut i = 0usize;
    let vf = _mm256_set1_epi16(neg_f as i16);
    while i + 16 <= len {
        // SAFETY: i + 16 <= len bounds both 16-byte loads and the store.
        unsafe {
            let vd16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(dp.add(i) as *const __m128i));
            let vp16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(pp.add(i) as *const __m128i));
            let s = _mm256_add_epi16(vd16, _mm256_mullo_epi16(vp16, vf));
            let r = barrett_u16x16_mod251(s);
            let packed = _mm_packus_epi16(_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r));
            _mm_storeu_si128(dp.add(i) as *mut __m128i, packed);
        }
        i += 16;
    }
    while i < len {
        dst[i] = f251_from_u32(dst[i] as u32 + neg_f as u32 * piv[i] as u32);
        i += 1;
    }
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn f251_dot_avx2(a: &[u8], b: &[u8]) -> u8 {
    let len = a.len();
    assert_eq!(len, b.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut i = 0usize;
    let mut vacc = _mm256_setzero_si256();
    while i + 16 <= len {
        // SAFETY: i + 16 <= len bounds both loads.
        unsafe {
            let va16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(ap.add(i) as *const __m128i));
            let vb16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(bp.add(i) as *const __m128i));
            vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(va16, vb16));
        }
        i += 16;
    }
    let s4 = _mm_add_epi32(_mm256_castsi256_si128(vacc), _mm256_extracti128_si256::<1>(vacc));
    let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
    let mut acc = _mm_cvtsi128_si32(s1) as u32;
    while i < len {
        acc += a[i] as u32 * b[i] as u32;
        i += 1;
    }
    f251_from_u32(acc)
}

// ---------------------------------------------------------------- GF(2^8) helpers
/// `x * v mod 0x11B` (branch-free).
#[inline(always)]
fn xtime_u8(v: u8) -> u8 {
    (v << 1) ^ (0x1B & 0u8.wrapping_sub(v >> 7))
}

/// Constant-time nibble tables for multiplication by `c`: `lo[k] = c*k`, `hi[k] = c*(k<<4)`.
/// Entry k is the XOR of c*x^i over the set bits i of k, selected with compare/AND masks:
/// no memory access and no branch depends on `c`.
#[inline(always)]
#[target_feature(enable = "sse2")]
fn gf_nibble_tables(c: u8) -> (__m128i, __m128i) {
    let k = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let mut lo = _mm_setzero_si128();
    let mut hi = _mm_setzero_si128();
    let mut v = c;
    for i in 0..8 {
        let bit = _mm_set1_epi8(1 << (i & 3));
        let sel = _mm_cmpeq_epi8(_mm_and_si128(k, bit), bit);
        let term = _mm_and_si128(sel, _mm_set1_epi8(v as i8));
        if i < 4 {
            lo = _mm_xor_si128(lo, term);
        } else {
            hi = _mm_xor_si128(hi, term);
        }
        v = xtime_u8(v);
    }
    (lo, hi)
}

/// Horizontal XOR of the 16 bytes of `x`.
#[inline(always)]
#[target_feature(enable = "sse2")]
fn hxor128(x: __m128i) -> u8 {
    let x = _mm_xor_si128(x, _mm_srli_si128::<8>(x));
    let x = _mm_xor_si128(x, _mm_srli_si128::<4>(x));
    let x = _mm_xor_si128(x, _mm_srli_si128::<2>(x));
    let x = _mm_xor_si128(x, _mm_srli_si128::<1>(x));
    _mm_cvtsi128_si32(x) as u8
}

/// Copy `src` (at most 16 bytes) into a zeroed 16-byte buffer for a vector tail.
#[inline(always)]
fn pad16(src: &[u8]) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[..src.len()].copy_from_slice(src);
    b
}

#[inline(always)]
#[target_feature(enable = "sse2")]
fn load16(b: &[u8; 16]) -> __m128i {
    // SAFETY: reads exactly the 16 bytes of `b`.
    unsafe { _mm_loadu_si128(b.as_ptr() as *const __m128i) }
}

#[inline(always)]
#[target_feature(enable = "sse2")]
fn store16(x: __m128i) -> [u8; 16] {
    let mut b = [0u8; 16];
    // SAFETY: writes exactly the 16 bytes of `b`.
    unsafe { _mm_storeu_si128(b.as_mut_ptr() as *mut __m128i, x) };
    b
}

// ---------------------------------------------------------------- GF(2^8) PSHUFB (no GFNI)
#[inline(always)]
#[target_feature(enable = "ssse3")]
fn pshufb_mul128(s: __m128i, tl: __m128i, th: __m128i) -> __m128i {
    let m = _mm_set1_epi8(0x0F);
    _mm_xor_si128(
        _mm_shuffle_epi8(tl, _mm_and_si128(s, m)),
        _mm_shuffle_epi8(th, _mm_and_si128(_mm_srli_epi16::<4>(s), m)),
    )
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn pshufb_mul256(s: __m256i, tl: __m256i, th: __m256i) -> __m256i {
    let m = _mm256_set1_epi8(0x0F);
    _mm256_xor_si256(
        _mm256_shuffle_epi8(tl, _mm256_and_si256(s, m)),
        _mm256_shuffle_epi8(th, _mm256_and_si256(_mm256_srli_epi16::<4>(s), m)),
    )
}

/// Tail of the axpy kernels: `dst ^= f(src)` for the last `< 16` bytes, through a zero-padded
/// vector (no scalar field multiply).
#[inline(always)]
#[target_feature(enable = "sse2")]
fn axpy_tail16(dst: &mut [u8], src: &[u8], f: impl Fn(__m128i) -> __m128i) {
    let m = store16(f(load16(&pad16(src))));
    for (d, mb) in dst.iter_mut().zip(m) {
        *d ^= mb;
    }
}

#[inline(always)]
#[target_feature(enable = "ssse3")]
fn gf_axpy_pshufb_ssse3(dst: &mut [u8], coeff: u8, src: &[u8]) {
    let len = dst.len();
    assert_eq!(len, src.len());
    let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
    let (tl, th) = gf_nibble_tables(coeff);
    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: i + 32 <= len bounds the loads and stores.
        unsafe {
            let s0 = _mm_loadu_si128(sp.add(i) as *const __m128i);
            let s1 = _mm_loadu_si128(sp.add(i + 16) as *const __m128i);
            let d0 = _mm_loadu_si128(dp.add(i) as *const __m128i);
            let d1 = _mm_loadu_si128(dp.add(i + 16) as *const __m128i);
            _mm_storeu_si128(dp.add(i) as *mut __m128i, _mm_xor_si128(d0, pshufb_mul128(s0, tl, th)));
            _mm_storeu_si128(dp.add(i + 16) as *mut __m128i, _mm_xor_si128(d1, pshufb_mul128(s1, tl, th)));
        }
        i += 32;
    }
    while i + 16 <= len {
        // SAFETY: i + 16 <= len.
        unsafe {
            let s0 = _mm_loadu_si128(sp.add(i) as *const __m128i);
            let d0 = _mm_loadu_si128(dp.add(i) as *const __m128i);
            _mm_storeu_si128(dp.add(i) as *mut __m128i, _mm_xor_si128(d0, pshufb_mul128(s0, tl, th)));
        }
        i += 16;
    }
    if i < len {
        axpy_tail16(&mut dst[i..], &src[i..], |s| pshufb_mul128(s, tl, th));
    }
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn gf_axpy_pshufb_avx2(dst: &mut [u8], coeff: u8, src: &[u8]) {
    let len = dst.len();
    assert_eq!(len, src.len());
    let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
    let (tl, th) = gf_nibble_tables(coeff);
    let (tl2, th2) = (_mm256_broadcastsi128_si256(tl), _mm256_broadcastsi128_si256(th));
    let mut i = 0usize;
    while i + 64 <= len {
        // SAFETY: i + 64 <= len bounds the loads and stores.
        unsafe {
            let s0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let s1 = _mm256_loadu_si256(sp.add(i + 32) as *const __m256i);
            let d0 = _mm256_loadu_si256(dp.add(i) as *const __m256i);
            let d1 = _mm256_loadu_si256(dp.add(i + 32) as *const __m256i);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, _mm256_xor_si256(d0, pshufb_mul256(s0, tl2, th2)));
            _mm256_storeu_si256(dp.add(i + 32) as *mut __m256i, _mm256_xor_si256(d1, pshufb_mul256(s1, tl2, th2)));
        }
        i += 64;
    }
    while i + 32 <= len {
        // SAFETY: i + 32 <= len.
        unsafe {
            let s0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let d0 = _mm256_loadu_si256(dp.add(i) as *const __m256i);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, _mm256_xor_si256(d0, pshufb_mul256(s0, tl2, th2)));
        }
        i += 32;
    }
    if i + 16 <= len {
        // SAFETY: i + 16 <= len.
        unsafe {
            let s0 = _mm_loadu_si128(sp.add(i) as *const __m128i);
            let d0 = _mm_loadu_si128(dp.add(i) as *const __m128i);
            _mm_storeu_si128(dp.add(i) as *mut __m128i, _mm_xor_si128(d0, pshufb_mul128(s0, tl, th)));
        }
        i += 16;
    }
    if i < len {
        axpy_tail16(&mut dst[i..], &src[i..], |s| pshufb_mul128(s, tl, th));
    }
}

// ---------------------------------------------------------------- GF(2^8) AVX2 shift-and-xor (no GFNI)
/// Variable x variable products in 8-bit lanes, MSB-first Horner: `p = x*p + a*b_k` for the
/// bits b_k of `b` from 7 down to 0. The bit is the sign of `b` after k doublings; `x*p` is
/// `p + p` XOR 0x1B where the sign of `p` was set.
#[inline(always)]
#[target_feature(enable = "avx2")]
fn shiftxor_mul256(a: __m256i, b: __m256i) -> __m256i {
    let z = _mm256_setzero_si256();
    let red = _mm256_set1_epi8(0x1B);
    let mut p = z;
    let mut bb = b;
    for _ in 0..8 {
        p = _mm256_xor_si256(_mm256_add_epi8(p, p), _mm256_and_si256(_mm256_cmpgt_epi8(z, p), red));
        p = _mm256_xor_si256(p, _mm256_and_si256(_mm256_cmpgt_epi8(z, bb), a));
        bb = _mm256_add_epi8(bb, bb);
    }
    p
}

#[inline(always)]
#[target_feature(enable = "sse2")]
fn shiftxor_mul128(a: __m128i, b: __m128i) -> __m128i {
    let z = _mm_setzero_si128();
    let red = _mm_set1_epi8(0x1B);
    let mut p = z;
    let mut bb = b;
    for _ in 0..8 {
        p = _mm_xor_si128(_mm_add_epi8(p, p), _mm_and_si128(_mm_cmpgt_epi8(z, p), red));
        p = _mm_xor_si128(p, _mm_and_si128(_mm_cmpgt_epi8(z, bb), a));
        bb = _mm_add_epi8(bb, bb);
    }
    p
}

#[inline(always)]
#[target_feature(enable = "avx2")]
fn gf_dot_shiftxor_avx2(a: &[u8], b: &[u8]) -> u8 {
    let len = a.len();
    assert_eq!(len, b.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut i = 0usize;
    let mut acc = _mm256_setzero_si256();
    while i + 32 <= len {
        // SAFETY: i + 32 <= len bounds both loads.
        unsafe {
            let va = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(bp.add(i) as *const __m256i);
            acc = _mm256_xor_si256(acc, shiftxor_mul256(va, vb));
        }
        i += 32;
    }
    let mut acc128 = _mm_xor_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
    if i + 16 <= len {
        // SAFETY: i + 16 <= len.
        unsafe {
            let va = _mm_loadu_si128(ap.add(i) as *const __m128i);
            let vb = _mm_loadu_si128(bp.add(i) as *const __m128i);
            acc128 = _mm_xor_si128(acc128, shiftxor_mul128(va, vb));
        }
        i += 16;
    }
    if i < len {
        acc128 = _mm_xor_si128(acc128, shiftxor_mul128(load16(&pad16(&a[i..])), load16(&pad16(&b[i..]))));
    }
    hxor128(acc128)
}

// ---------------------------------------------------------------- GF(2^8) GFNI
#[inline(always)]
#[target_feature(enable = "avx2,gfni")]
fn gf_axpy_gfni(dst: &mut [u8], coeff: u8, src: &[u8]) {
    let len = dst.len();
    assert_eq!(len, src.len());
    let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
    let vc = _mm256_set1_epi8(coeff as i8);
    let vc1 = _mm_set1_epi8(coeff as i8);
    let mut i = 0usize;
    while i + 64 <= len {
        // SAFETY: i + 64 <= len bounds the loads and stores.
        unsafe {
            let s0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let s1 = _mm256_loadu_si256(sp.add(i + 32) as *const __m256i);
            let d0 = _mm256_loadu_si256(dp.add(i) as *const __m256i);
            let d1 = _mm256_loadu_si256(dp.add(i + 32) as *const __m256i);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(s0, vc)));
            _mm256_storeu_si256(dp.add(i + 32) as *mut __m256i, _mm256_xor_si256(d1, _mm256_gf2p8mul_epi8(s1, vc)));
        }
        i += 64;
    }
    while i + 32 <= len {
        // SAFETY: i + 32 <= len.
        unsafe {
            let s0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
            let d0 = _mm256_loadu_si256(dp.add(i) as *const __m256i);
            _mm256_storeu_si256(dp.add(i) as *mut __m256i, _mm256_xor_si256(d0, _mm256_gf2p8mul_epi8(s0, vc)));
        }
        i += 32;
    }
    if i + 16 <= len {
        // SAFETY: i + 16 <= len.
        unsafe {
            let s0 = _mm_loadu_si128(sp.add(i) as *const __m128i);
            let d0 = _mm_loadu_si128(dp.add(i) as *const __m128i);
            _mm_storeu_si128(dp.add(i) as *mut __m128i, _mm_xor_si128(d0, _mm_gf2p8mul_epi8(s0, vc1)));
        }
        i += 16;
    }
    if i < len {
        axpy_tail16(&mut dst[i..], &src[i..], |s| _mm_gf2p8mul_epi8(s, vc1));
    }
}

#[inline(always)]
#[target_feature(enable = "avx2,gfni")]
fn gf_dot_gfni(a: &[u8], b: &[u8]) -> u8 {
    let len = a.len();
    assert_eq!(len, b.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut i = 0usize;
    let mut acc = _mm256_setzero_si256();
    while i + 32 <= len {
        // SAFETY: i + 32 <= len bounds both loads.
        unsafe {
            let va = _mm256_loadu_si256(ap.add(i) as *const __m256i);
            let vb = _mm256_loadu_si256(bp.add(i) as *const __m256i);
            acc = _mm256_xor_si256(acc, _mm256_gf2p8mul_epi8(va, vb));
        }
        i += 32;
    }
    let mut acc128 = _mm_xor_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
    if i + 16 <= len {
        // SAFETY: i + 16 <= len.
        unsafe {
            let va = _mm_loadu_si128(ap.add(i) as *const __m128i);
            let vb = _mm_loadu_si128(bp.add(i) as *const __m128i);
            acc128 = _mm_xor_si128(acc128, _mm_gf2p8mul_epi8(va, vb));
        }
        i += 16;
    }
    if i < len {
        acc128 = _mm_xor_si128(acc128, _mm_gf2p8mul_epi8(load16(&pad16(&a[i..])), load16(&pad16(&b[i..]))));
    }
    hxor128(acc128)
}

/// Element-wise products of 32 pairs, for the exhaustive self-test of the vector multipliers.
#[target_feature(enable = "avx2")]
fn mul32_shiftxor(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut o = [0u8; 32];
    // SAFETY: 32-byte loads and store on 32-byte arrays.
    unsafe {
        let p = shiftxor_mul256(
            _mm256_loadu_si256(a.as_ptr() as *const __m256i),
            _mm256_loadu_si256(b.as_ptr() as *const __m256i),
        );
        _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, p);
    }
    o
}

#[target_feature(enable = "avx2,gfni")]
fn mul32_gfni(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut o = [0u8; 32];
    // SAFETY: 32-byte loads and store on 32-byte arrays.
    unsafe {
        let p = _mm256_gf2p8mul_epi8(
            _mm256_loadu_si256(a.as_ptr() as *const __m256i),
            _mm256_loadu_si256(b.as_ptr() as *const __m256i),
        );
        _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, p);
    }
    o
}

// ---------------------------------------------------------------- dispatch tables (self-test)
type Axpy8 = fn(&mut [u8], u8, &[u8]);
type Dot8 = fn(&[u8], &[u8]) -> u8;

/// (label, available, kernel) for every GF(2^8) axpy path. The unsafe target-feature calls are
/// guarded by the `available` flag.
fn gf_axpy_paths(cpu: &Cpu) -> Vec<(&'static str, bool, Axpy8)> {
    let paths: [(&'static str, bool, Axpy8); 4] = [
        ("portable SWAR (cortex_m3)", true, cm3_gf::axpy_swar as Axpy8),
        ("PSHUFB SSSE3", cpu.ssse3, |d, c, s| {
            // SAFETY: only called when SSSE3 was detected.
            unsafe { gf_axpy_pshufb_ssse3(d, c, s) }
        }),
        ("PSHUFB AVX2", cpu.avx2, |d, c, s| {
            // SAFETY: only called when AVX2 was detected.
            unsafe { gf_axpy_pshufb_avx2(d, c, s) }
        }),
        ("GFNI vgf2p8mulb", cpu.gfni_avx2(), |d, c, s| {
            // SAFETY: only called when GFNI and AVX2 were detected.
            unsafe { gf_axpy_gfni(d, c, s) }
        }),
    ];
    paths.to_vec()
}

fn gf_dot_paths(cpu: &Cpu) -> Vec<(&'static str, bool, Dot8)> {
    let paths: [(&'static str, bool, Dot8); 4] = [
        ("portable clmul (cortex_m3)", true, cm3_gf::dot_clmul as Dot8),
        ("portable bit-sliced (cortex_m3)", true, cm3_gf::dot_bitsliced as Dot8),
        ("AVX2 shift-xor", cpu.avx2, |a, b| {
            // SAFETY: only called when AVX2 was detected.
            unsafe { gf_dot_shiftxor_avx2(a, b) }
        }),
        ("GFNI vgf2p8mulb", cpu.gfni_avx2(), |a, b| {
            // SAFETY: only called when GFNI and AVX2 were detected.
            unsafe { gf_dot_gfni(a, b) }
        }),
    ];
    paths.to_vec()
}

fn self_test(cpu: &Cpu) {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    assert_eq!(gf_mul_ref(0x57, 0x83), 0xC1);
    let axpys: Vec<_> = gf_axpy_paths(cpu).into_iter().filter(|p| p.1).collect();
    let dots: Vec<_> = gf_dot_paths(cpu).into_iter().filter(|p| p.1).collect();

    // every product c*s through every axpy path (also checks the constant-time table build)
    let all: Vec<u8> = (0..=255).collect();
    for c in 0..=255u8 {
        let expect: Vec<u8> = all.iter().map(|&s| gf_mul_ref(c, s)).collect();
        for (name, _, f) in &axpys {
            let mut d = vec![0u8; 256];
            f(&mut d, c, &all);
            assert_eq!(d, expect, "{name}: c = {c}");
        }
    }
    // every product a*b through the vector variable x variable multipliers
    for a in 0..=255u8 {
        let va = [a; 32];
        for vb in all.as_chunks::<32>().0 {
            let expect: Vec<u8> = vb.iter().map(|&b| gf_mul_ref(a, b)).collect();
            if cpu.avx2 {
                // SAFETY: AVX2 detected.
                assert_eq!(unsafe { mul32_shiftxor(&va, vb) }.to_vec(), expect, "shift-xor a = {a}");
            }
            if cpu.gfni_avx2() {
                // SAFETY: GFNI and AVX2 detected.
                assert_eq!(unsafe { mul32_gfni(&va, vb) }.to_vec(), expect, "gfni a = {a}");
            }
        }
    }
    for len in [1usize, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 80, 156, 228, 306] {
        let src: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
        let d0: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
        for c in [0u8, 1, 2, 0x53, 0xCA, 0xFF] {
            let expect: Vec<u8> = d0.iter().zip(&src).map(|(&d, &s)| d ^ gf_mul_ref(c, s)).collect();
            for (name, _, f) in &axpys {
                let mut d = d0.clone();
                f(&mut d, c, &src);
                assert_eq!(d, expect, "{name}: len {len} c {c}");
            }
        }
        let dexp = src.iter().zip(&d0).fold(0u8, |s, (&x, &y)| s ^ gf_mul_ref(x, y));
        for (name, _, f) in &dots {
            assert_eq!(f(&src, &d0), dexp, "{name}: len {len}");
        }
        // F_251
        let a: Vec<u8> = (0..len).map(|_| rng.f251()).collect();
        let b: Vec<u8> = (0..len).map(|_| rng.f251()).collect();
        let dexp = (a.iter().zip(&b).map(|(&x, &y)| x as u64 * y as u64).sum::<u64>() % 251) as u8;
        assert_eq!(f251_dot_scalar(&a, &b), dexp, "F251 dot scalar len {len}");
        let mut acc = vec![12345u32; len];
        f251_axpy_u32_scalar(&mut acc, 250, &a);
        for j in 0..len {
            assert_eq!(acc[j], 12345 + 250 * a[j] as u32);
        }
        for neg_f in [0u8, 1, 2, 77, 125, 250] {
            let mut d = b.clone();
            f251_row_elim_scalar(&mut d, neg_f, &a);
            for j in 0..len {
                assert_eq!(d[j] as u32, (b[j] as u32 + neg_f as u32 * a[j] as u32) % 251);
            }
        }
        if cpu.avx2 {
            // SAFETY: AVX2 detected.
            unsafe {
                assert_eq!(f251_dot_avx2(&a, &b), dexp, "F251 dot AVX2 len {len}");
                let mut acc = vec![12345u32; len];
                f251_axpy_u32_avx2(&mut acc, 250, &a);
                for j in 0..len {
                    assert_eq!(acc[j], 12345 + 250 * a[j] as u32);
                }
                for neg_f in [0u8, 1, 2, 77, 125, 250] {
                    let mut d = b.clone();
                    f251_row_elim_avx2(&mut d, neg_f, &a);
                    for j in 0..len {
                        assert_eq!(d[j] as u32, (b[j] as u32 + neg_f as u32 * a[j] as u32) % 251);
                    }
                }
            }
        }
    }
    // worst case of the u16 Barrett (dst = piv = 250, every factor), as in simd.rs tests
    if cpu.avx2 {
        let piv = vec![250u8; 48];
        for neg_f in 0..251u32 {
            let mut d = vec![250u8; 48];
            // SAFETY: AVX2 detected.
            unsafe { f251_row_elim_avx2(&mut d, neg_f as u8, &piv) };
            assert!(d.iter().all(|&x| x as u32 == (250 + neg_f * 250) % 251));
        }
    }
    println!("self-test OK (x86_64, bit-exact vs scalar): GF axpy [{}]; GF dot [{}]; F251 [scalar{}]",
        names(&axpys), names(&dots), if cpu.avx2 { ", AVX2" } else { "" });
}

fn names<T>(v: &[(&'static str, bool, T)]) -> String {
    v.iter().map(|p| p.0).collect::<Vec<_>>().join(", ")
}

// ---------------------------------------------------------------- hot-cache measurements
/// Inputs for one row length.
struct Row {
    n: usize,
    s251: Vec<u8>,
    b251: Vec<u8>,
    s256: Vec<u8>,
    b256: Vec<u8>,
    coeffs: Vec<u8>,
}

/// ns per element for one kernel call, from a closure that runs it `REPS` times.
fn per_elem(t: f64, n: usize) -> f64 {
    t / (REPS * n) as f64
}

/// Portable kernels (no target features beyond the x86_64 baseline).
fn hot_portable(r: &Row) -> Vec<(&'static str, &'static str, f64)> {
    let n = r.n;
    let mut acc32 = vec![0u32; n];
    let mut acc8 = vec![0u8; n];
    let mut row = r.b251.clone();
    let mut out = vec![0u8; n];
    let mut ci = 0usize;
    let mut v = Vec::new();
    let t = bench(|| {
        for k in 0..REPS {
            f251_axpy_u32_scalar(black_box(&mut acc32), r.coeffs[(ci + k) & 63], black_box(&r.s251));
        }
        ci += 1;
    }, 20.0);
    v.push(("F251 axpy_u32", "portable (simd.rs scalar)", per_elem(t, n)));
    let t = bench(|| {
        for k in 0..REPS {
            f251_row_elim_scalar(black_box(&mut row), r.coeffs[(ci + k) & 63], black_box(&r.s251));
        }
        ci += 1;
    }, 20.0);
    v.push(("F251 row_elim", "portable (simd.rs scalar)", per_elem(t, n)));
    let t = bench(|| {
        for _ in 0..REPS {
            black_box(f251_dot_scalar(black_box(&r.s251), black_box(&r.b251)));
        }
    }, 20.0);
    v.push(("F251 dot", "portable (simd.rs scalar)", per_elem(t, n)));
    let t = bench(|| {
        for _ in 0..REPS {
            f251_reduce_u32_scalar(black_box(&acc32), black_box(&mut out));
        }
    }, 20.0);
    v.push(("F251 reduce u32", "scalar Barrett (kem.rs)", per_elem(t, n)));
    let t = bench(|| {
        for k in 0..REPS {
            cm3_gf::axpy_swar(black_box(&mut acc8), r.coeffs[(ci + k) & 63], black_box(&r.s256));
        }
        ci += 1;
    }, 20.0);
    v.push(("GF axpy", "portable SWAR (cortex_m3)", per_elem(t, n)));
    let t = bench(|| {
        for _ in 0..REPS {
            black_box(cm3_gf::dot_bitsliced(black_box(&r.s256), black_box(&r.b256)));
        }
    }, 20.0);
    v.push(("GF dot", "portable bit-sliced (cortex_m3)", per_elem(t, n)));
    black_box((&acc32, &acc8, &row, &out));
    v
}

#[target_feature(enable = "ssse3")]
fn hot_ssse3(r: &Row) -> Vec<(&'static str, &'static str, f64)> {
    let n = r.n;
    let mut acc8 = vec![0u8; n];
    let mut ci = 0usize;
    let t = bench(|| {
        for k in 0..REPS {
            gf_axpy_pshufb_ssse3(black_box(&mut acc8), r.coeffs[(ci + k) & 63], black_box(&r.s256));
        }
        ci += 1;
    }, 20.0);
    black_box(&acc8);
    vec![("GF axpy", "PSHUFB SSSE3 (no GFNI)", per_elem(t, n))]
}

#[target_feature(enable = "avx2")]
fn hot_avx2(r: &Row) -> Vec<(&'static str, &'static str, f64)> {
    let n = r.n;
    let mut acc32 = vec![0u32; n];
    let mut acc8 = vec![0u8; n];
    let mut row = r.b251.clone();
    let mut ci = 0usize;
    let mut v = Vec::new();
    let t = bench(|| {
        for k in 0..REPS {
            f251_axpy_u32_avx2(black_box(&mut acc32), r.coeffs[(ci + k) & 63], black_box(&r.s251));
        }
        ci += 1;
    }, 20.0);
    v.push(("F251 axpy_u32", "AVX2 (simd.rs; LLVM: vpmaddwd)", per_elem(t, n)));
    let t = bench(|| {
        for k in 0..REPS {
            f251_row_elim_avx2(black_box(&mut row), r.coeffs[(ci + k) & 63], black_box(&r.s251));
        }
        ci += 1;
    }, 20.0);
    v.push(("F251 row_elim", "AVX2 u16 Barrett (simd.rs)", per_elem(t, n)));
    let t = bench(|| {
        for _ in 0..REPS {
            black_box(f251_dot_avx2(black_box(&r.s251), black_box(&r.b251)));
        }
    }, 20.0);
    v.push(("F251 dot", "AVX2 vpmaddwd (simd.rs)", per_elem(t, n)));
    let t = bench(|| {
        for k in 0..REPS {
            gf_axpy_pshufb_avx2(black_box(&mut acc8), r.coeffs[(ci + k) & 63], black_box(&r.s256));
        }
        ci += 1;
    }, 20.0);
    v.push(("GF axpy", "PSHUFB AVX2 (no GFNI)", per_elem(t, n)));
    let t = bench(|| {
        for _ in 0..REPS {
            black_box(gf_dot_shiftxor_avx2(black_box(&r.s256), black_box(&r.b256)));
        }
    }, 20.0);
    v.push(("GF dot", "AVX2 shift-xor (no GFNI)", per_elem(t, n)));
    black_box((&acc32, &acc8, &row));
    v
}

#[target_feature(enable = "avx2,gfni")]
fn hot_gfni(r: &Row) -> Vec<(&'static str, &'static str, f64)> {
    let n = r.n;
    let mut acc8 = vec![0u8; n];
    let mut ci = 0usize;
    let t_axpy = bench(|| {
        for k in 0..REPS {
            gf_axpy_gfni(black_box(&mut acc8), r.coeffs[(ci + k) & 63], black_box(&r.s256));
        }
        ci += 1;
    }, 20.0);
    let t_dot = bench(|| {
        for _ in 0..REPS {
            black_box(gf_dot_gfni(black_box(&r.s256), black_box(&r.b256)));
        }
    }, 20.0);
    black_box(&acc8);
    vec![
        ("GF axpy", "GFNI vgf2p8mulb", per_elem(t_axpy, n)),
        ("GF dot", "GFNI vgf2p8mulb", per_elem(t_dot, n)),
    ]
}

// ---------------------------------------------------------------- sum_i r_i M_i and Gauss-Jordan
/// C = sum_{i<K} r_i M_i, F_251: per-row u32 axpy into lazy accumulators, scalar reduction.
/// `stride` = 0 reuses M_0 (L1-resident), 1 walks all K matrices.
macro_rules! sigma_f251 {
    ($name:ident, $feat:literal, $axpy:ident) => {
        #[target_feature(enable = $feat)]
        fn $name(acc32: &mut [u32], out: &mut [u8], m: &[u8], r: &[u8], n: usize, k: usize, stride: usize) {
            let nn = n * n;
            acc32.iter_mut().for_each(|x| *x = 0);
            for i in 0..k {
                let mi = &m[(i * stride) * nn..(i * stride + 1) * nn];
                for row in 0..n {
                    $axpy(&mut acc32[row * n..(row + 1) * n], r[i], &mi[row * n..(row + 1) * n]);
                }
            }
            f251_reduce_u32_scalar(acc32, out);
            black_box(&out);
        }
    };
}
sigma_f251!(sigma_f251_scalar, "sse2", f251_axpy_u32_scalar);
sigma_f251!(sigma_f251_avx2, "avx2", f251_axpy_u32_avx2);

/// C = sum_{i<K} r_i M_i, GF(2^8): one axpy over the whole matrix per coefficient (one table
/// build per r_i), or per row (`per_row`, a table build per row as in the streaming loop).
macro_rules! sigma_gf {
    ($name:ident, $feat:literal, $axpy:ident) => {
        #[target_feature(enable = $feat)]
        fn $name(acc8: &mut [u8], m: &[u8], r: &[u8], n: usize, k: usize, stride: usize, per_row: bool) {
            let nn = n * n;
            acc8.iter_mut().for_each(|x| *x = 0);
            for i in 0..k {
                let mi = &m[(i * stride) * nn..(i * stride + 1) * nn];
                if per_row {
                    for row in 0..n {
                        $axpy(&mut acc8[row * n..(row + 1) * n], r[i], &mi[row * n..(row + 1) * n]);
                    }
                } else {
                    $axpy(acc8, r[i], mi);
                }
            }
            black_box(&acc8);
        }
    };
}
sigma_gf!(sigma_gf_ssse3, "ssse3", gf_axpy_pshufb_ssse3);
sigma_gf!(sigma_gf_avx2, "avx2", gf_axpy_pshufb_avx2);
sigma_gf!(sigma_gf_gfni, "avx2,gfni", gf_axpy_gfni);

/// Fixed-schedule full elimination of an m x w system (pivot search, swaps and inversion
/// omitted in both fields, as in the aarch64 benchmark).
macro_rules! gj {
    ($name:ident, $feat:literal, $elim:ident, f251) => {
        #[target_feature(enable = $feat)]
        fn $name(a: &mut [u8], base: &[u8], m: usize, w: usize, k: usize) {
            a.copy_from_slice(base);
            let mut piv = vec![0u8; w];
            for c in 0..k {
                piv[c..].copy_from_slice(&a[c * w + c..(c + 1) * w]);
                for i in 0..m {
                    if i != c {
                        let f = a[i * w + c];
                        let nf = (251 - f as u32) as u8 % 251;
                        $elim(&mut a[i * w + c..(i + 1) * w], nf, &piv[c..]);
                    }
                }
            }
            black_box(&a);
        }
    };
    ($name:ident, $feat:literal, $elim:ident, gf) => {
        #[target_feature(enable = $feat)]
        fn $name(a: &mut [u8], base: &[u8], m: usize, w: usize, k: usize) {
            a.copy_from_slice(base);
            let mut piv = vec![0u8; w];
            for c in 0..k {
                piv[c..].copy_from_slice(&a[c * w + c..(c + 1) * w]);
                for i in 0..m {
                    if i != c {
                        let f = a[i * w + c];
                        $elim(&mut a[i * w + c..(i + 1) * w], f, &piv[c..]);
                    }
                }
            }
            black_box(&a);
        }
    };
}
gj!(gj_f251_scalar, "sse2", f251_row_elim_scalar, f251);
gj!(gj_f251_avx2, "avx2", f251_row_elim_avx2, f251);
gj!(gj_gf_ssse3, "ssse3", gf_axpy_pshufb_ssse3, gf);
gj!(gj_gf_avx2, "avx2", gf_axpy_pshufb_avx2, gf);
gj!(gj_gf_gfni, "avx2,gfni", gf_axpy_gfni, gf);

fn fmt_ns(v: Option<f64>) -> String {
    v.map_or("        n/a".to_string(), |t| format!("{t:>7.3} ns/e"))
}

pub fn run() {
    let cpu = Cpu::detect();
    println!("== x86_64: {} ==", cpu_model());
    println!("   CPU features: SSSE3 {}, AVX2 {}, GFNI {}{}, PCLMULQDQ {}, AVX-512BW {}",
        yes(cpu.ssse3), yes(cpu.avx2), yes(cpu.gfni), if cpu.gfni_hidden { " (present, hidden by F256_NO_GFNI)" } else { "" },
        yes(cpu.pclmul), yes(cpu.avx512bw));
    self_test(&cpu);
    let f251_path = if cpu.avx2 { "AVX2 (simd.rs)" } else { "portable scalar" };
    let gf_path = if cpu.avx2 { "PSHUFB AVX2" } else if cpu.ssse3 { "PSHUFB SSSE3" } else { "none" };
    println!("   paths: F251 = {f251_path}; GF without GFNI = {gf_path}; GF with GFNI = {}",
        if cpu.gfni_avx2() { "vgf2p8mulb (VEX, 256-bit)" } else { "n/a (CPU has no GFNI)" });

    let mut rng = Rng(0xdead_beef_cafe_f00d);
    let ns = [156usize, 228, 306];
    // (kernel, path) -> ns/e per n
    let mut table: Vec<(&'static str, &'static str, [Option<f64>; 3])> = Vec::new();
    let mut put = |k: &'static str, p: &'static str, col: usize, t: f64| {
        if let Some(e) = table.iter_mut().find(|e| e.0 == k && e.1 == p) {
            e.2[col] = Some(t);
        } else {
            let mut v = [None; 3];
            v[col] = Some(t);
            table.push((k, p, v));
        }
    };
    for (col, &n) in ns.iter().enumerate() {
        let r = Row {
            n,
            s251: (0..n).map(|_| rng.f251()).collect(),
            b251: (0..n).map(|_| rng.f251()).collect(),
            s256: (0..n).map(|_| rng.byte()).collect(),
            b256: (0..n).map(|_| rng.byte()).collect(),
            coeffs: (0..64).map(|_| rng.f251()).collect(),
        };
        let mut all = hot_portable(&r);
        if cpu.ssse3 {
            // SAFETY: SSSE3 detected.
            all.extend(unsafe { hot_ssse3(&r) });
        }
        if cpu.avx2 {
            // SAFETY: AVX2 detected.
            all.extend(unsafe { hot_avx2(&r) });
        }
        if cpu.gfni_avx2() {
            // SAFETY: GFNI and AVX2 detected.
            all.extend(unsafe { hot_gfni(&r) });
        }
        for (k, p, t) in all {
            put(k, p, col, t);
        }
    }
    if !cpu.gfni_avx2() {
        put("GF axpy", "GFNI vgf2p8mulb", 0, f64::NAN);
        put("GF dot", "GFNI vgf2p8mulb", 0, f64::NAN);
    }
    let order = ["F251 axpy_u32", "GF axpy", "F251 row_elim", "F251 dot", "GF dot", "F251 reduce u32"];
    table.sort_by_key(|e| order.iter().position(|&o| o == e.0).unwrap_or(99));

    println!("\n== Hot-cache kernel throughput, x86_64 (one row, repeated; best of 40; ns per element) ==");
    println!("   GF row elimination is the GF axpy kernel. 'n/a' = not available on this CPU.");
    println!("{:<16} {:<34} | {:>12} {:>12} {:>12}", "kernel", "path", "n=156", "n=228", "n=306");
    for (k, p, v) in &table {
        let cells: Vec<String> = v.iter().map(|x| fmt_ns(x.filter(|t| t.is_finite()))).collect();
        println!("{k:<16} {p:<34} | {:>12} {:>12} {:>12}", cells[0], cells[1], cells[2]);
    }

    println!("\n== Encaps-shaped kernel: C = sum_(i<K) r_i M_i, M_i pre-expanded in memory, 1 thread, x86_64 ==");
    println!("   (F251: per-row axpy_u32 + final scalar reduction; GF: one table build per r_i; 'hot' reuses one M)");
    for &(name, n, k) in &[("L1 (52,156,101,40)", 156usize, 101usize), ("L3 (76,228,152,60)", 228, 152), ("L5 (102,306,202,82)", 306, 202)] {
        let nn = n * n;
        let m251: Vec<u8> = (0..k * nn).map(|_| rng.f251()).collect();
        let m256: Vec<u8> = (0..k * nn).map(|_| rng.byte()).collect();
        let r251: Vec<u8> = (0..k).map(|_| rng.f251()).collect();
        let r256: Vec<u8> = (0..k).map(|_| rng.byte()).collect();
        let mut acc32 = vec![0u32; nn];
        let mut acc8 = vec![0u8; nn];
        let mut out = vec![0u8; nn];
        let mut f251 = |stride: usize| {
            if cpu.avx2 {
                // SAFETY: AVX2 detected.
                unsafe { sigma_f251_avx2(&mut acc32, &mut out, &m251, &r251, n, k, stride) }
            } else {
                // SAFETY: SSE2 is part of the x86_64 baseline.
                unsafe { sigma_f251_scalar(&mut acc32, &mut out, &m251, &r251, n, k, stride) }
            }
        };
        let t251 = bench(|| f251(1), 200.0);
        let t251h = bench(|| f251(0), 200.0);
        let mut gf = |stride: usize, per_row: bool| {
            if cpu.avx2 {
                // SAFETY: AVX2 detected.
                unsafe { sigma_gf_avx2(&mut acc8, &m256, &r256, n, k, stride, per_row) }
            } else if cpu.ssse3 {
                // SAFETY: SSSE3 detected.
                unsafe { sigma_gf_ssse3(&mut acc8, &m256, &r256, n, k, stride, per_row) }
            }
        };
        let tg = bench(|| gf(1, false), 200.0);
        let tgh = bench(|| gf(0, false), 200.0);
        let tgr = bench(|| gf(1, true), 200.0);
        let gfni = if cpu.gfni_avx2() {
            let mut acc8g = vec![0u8; nn];
            // SAFETY: GFNI and AVX2 detected.
            let t = bench(|| unsafe { sigma_gf_gfni(&mut acc8g, &m256, &r256, n, k, 1, false) }, 200.0);
            // SAFETY: GFNI and AVX2 detected.
            let th = bench(|| unsafe { sigma_gf_gfni(&mut acc8g, &m256, &r256, n, k, 0, false) }, 200.0);
            format!("GF GFNI: {:>6.3} ms (hot {:>6.3}) | speedup GFNI/F251 = {:.2}x (hot {:.2}x)", t / 1e6, th / 1e6, t251 / t, t251h / th)
        } else {
            "GF GFNI: n/a".to_string()
        };
        println!("{name:<24} K*n^2={:>5.2}M | F251 {f251_path}: {:>6.3} ms (hot {:>6.3}) | GF {gf_path}: {:>6.3} ms (hot {:>6.3}; per-row tables {:>6.3}) | speedup {gf_path}/F251 = {:.2}x (hot {:.2}x) | {gfni}",
            (k * nn) as f64 / 1e6, t251 / 1e6, t251h / 1e6, tg / 1e6, tgh / 1e6, tgr / 1e6, t251 / tg, t251h / tgh);
    }

    println!("\n== Gauss-Jordan elimination kernel (decaps solve: 3n x (K+1) system, one branch), x86_64 ==");
    for &(name, n, k) in &[("L1", 156usize, 101usize), ("L3", 228, 152), ("L5", 306, 202)] {
        let (m, w) = (3 * n, k + 1);
        let base251: Vec<u8> = (0..m * w).map(|_| rng.f251()).collect();
        let base256: Vec<u8> = (0..m * w).map(|_| rng.byte()).collect();
        let mut a251 = base251.clone();
        let mut a256 = base256.clone();
        let t251 = bench(|| {
            if cpu.avx2 {
                // SAFETY: AVX2 detected.
                unsafe { gj_f251_avx2(&mut a251, &base251, m, w, k) }
            } else {
                // SAFETY: SSE2 is part of the x86_64 baseline.
                unsafe { gj_f251_scalar(&mut a251, &base251, m, w, k) }
            }
        }, 200.0);
        let t256 = bench(|| {
            if cpu.avx2 {
                // SAFETY: AVX2 detected.
                unsafe { gj_gf_avx2(&mut a256, &base256, m, w, k) }
            } else if cpu.ssse3 {
                // SAFETY: SSSE3 detected.
                unsafe { gj_gf_ssse3(&mut a256, &base256, m, w, k) }
            }
        }, 200.0);
        let gfni = if cpu.gfni_avx2() {
            // SAFETY: GFNI and AVX2 detected.
            let t = bench(|| unsafe { gj_gf_gfni(&mut a256, &base256, m, w, k) }, 200.0);
            format!("GF GFNI {:.3} ms ({:.2}x)", t / 1e6, t251 / t)
        } else {
            "GF GFNI n/a".to_string()
        };
        println!("{name}: {m} x {w}: F251 row_elim {f251_path} {:.3} ms | GF {gf_path} {:.3} ms ({:.2}x) | {gfni}",
            t251 / 1e6, t256 / 1e6, t251 / t256);
    }

    crate::e2e::solve_rows(&mut rng, &crate::e2e::gf_impls());

    sampling_costs(&mut rng);
}
