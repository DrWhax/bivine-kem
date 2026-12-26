//! Constant-time SIMD kernels over F_251 for ARM64 NEON (`aarch64`) and x86_64 AVX2,
//! with bit-exact portable scalar fallbacks on all other targets.
//!
//! Every SIMD kernel is 100% branchless on secret data (zero hardware division,
//! zero secret-dependent branches or table lookups) and is verified bit-exact
//! against its scalar reference in unit tests (and the `u16` Barrett reduction
//! `barrett_u16_exact` is machine-checked in Lean 4 for all `s <= 62750`).

use crate::field::Fp;

/// Scalar reference dot product over F_251.
#[inline]
pub fn dot_fp_scalar(a: &[Fp], b: &[Fp]) -> Fp {
    assert_eq!(a.len(), b.len());
    let mut acc: u64 = 0;
    for i in 0..a.len() {
        // 32x32->32 product (<= 62_500) widened for the add: avoids a 64-bit multiply
        // (`UMULL`, variable-time on Cortex-M3) on 32-bit targets.
        acc += ((a[i].value() as u32) * (b[i].value() as u32)) as u64;
    }
    Fp::from_u64(acc)
}

/// Scalar reference `dst[j] += coeff * src[j]` into `u32` accumulators.
#[inline]
pub fn axpy_u32_scalar(dst: &mut [u32], coeff: u8, src: &[Fp]) {
    assert_eq!(dst.len(), src.len());
    let c = coeff as u32;
    for j in 0..dst.len() {
        dst[j] += c * (src[j].value() as u32);
    }
}

/// Scalar reference constant-time row elimination: `dst[j] = (dst[j] - factor * piv[j]) mod 251`.
#[inline]
pub fn ct_row_elim_scalar(dst: &mut [Fp], factor: Fp, piv: &[Fp]) {
    assert_eq!(dst.len(), piv.len());
    for j in 0..dst.len() {
        dst[j] -= factor * piv[j];
    }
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

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;
    use crate::field::Fp;

    /// Vectorized `u16` Barrett reduction mod 251 for 8 lanes (`s <= 62750`).
    ///
    /// Uses `q = (s * 261) >> 16` where `261 * 251 = 65511 = 2^16 - 25`.
    /// For every `s <= 62750`, `0 <= s - 251*q <= 274 < 2*251`, so ONE single
    /// branchless conditional subtraction of 251 yields exact `s % 251`.
    #[inline(always)]
    unsafe fn barrett_u16x8_mod251(s: uint16x8_t) -> uint16x8_t {
        unsafe {
            let v261 = vdup_n_u16(261);
            let v251 = vdupq_n_u16(251);
            let lo32 = vmull_u16(vget_low_u16(s), v261);
            let hi32 = vmull_u16(vget_high_u16(s), v261);
            let q_lo = vshrn_n_u32::<16>(lo32);
            let q_hi = vshrn_n_u32::<16>(hi32);
            let q = vcombine_u16(q_lo, q_hi);
            // r = s - q * 251  (guaranteed in 0..=274)
            let r = vmlsq_u16(s, q, v251);
            // One branchless conditional subtraction: if r >= 251 then r - 251 else r
            let cmp = vcgeq_u16(r, v251);
            let sub = vandq_u16(cmp, v251);
            vsubq_u16(r, sub)
        }
    }

    #[inline]
    pub fn dot_fp(a: &[Fp], b: &[Fp]) -> Fp {
        let len = a.len();
        assert_eq!(len, b.len());
        let a_ptr = a.as_ptr() as *const u8;
        let b_ptr = b.as_ptr() as *const u8;
        let mut i = 0usize;
        let mut total: u64 = 0;
        // Chunk every 65,536 elements (<= 4.096B < u32::MAX) so arbitrary-length slices never wrap u32.
        while i < len {
            let chunk_end = core::cmp::min(len, i + 65_536);
            let mut acc: u32 = unsafe {
                let mut vacc0 = vdupq_n_u32(0);
                let mut vacc1 = vdupq_n_u32(0);
                while i + 16 <= chunk_end {
                    let va = vld1q_u8(a_ptr.add(i));
                    let vb = vld1q_u8(b_ptr.add(i));
                    let prod_lo = vmull_u8(vget_low_u8(va), vget_low_u8(vb));
                    let prod_hi = vmull_high_u8(va, vb);
                    vacc0 = vpadalq_u16(vacc0, prod_lo);
                    vacc1 = vpadalq_u16(vacc1, prod_hi);
                    i += 16;
                }
                vaddvq_u32(vaddq_u32(vacc0, vacc1))
            };
            while i < chunk_end {
                acc += (a[i].value() as u32) * (b[i].value() as u32);
                i += 1;
            }
            total += acc as u64;
        }
        Fp::from_u64(total)
    }

    #[inline]
    pub fn axpy_u32(dst: &mut [u32], coeff: u8, src: &[Fp]) {
        let len = dst.len();
        assert_eq!(len, src.len());
        let src_ptr = src.as_ptr() as *const u8;
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        unsafe {
            let vc_lo = vdup_n_u8(coeff);
            let vc_q = vdupq_n_u8(coeff);
            while i + 16 <= len {
                let vs = vld1q_u8(src_ptr.add(i));
                let p_lo = vmull_u8(vget_low_u8(vs), vc_lo);
                let p_hi = vmull_high_u8(vs, vc_q);

                let d0 = vld1q_u32(dst_ptr.add(i));
                let d1 = vld1q_u32(dst_ptr.add(i + 4));
                let d2 = vld1q_u32(dst_ptr.add(i + 8));
                let d3 = vld1q_u32(dst_ptr.add(i + 12));

                vst1q_u32(dst_ptr.add(i), vaddw_u16(d0, vget_low_u16(p_lo)));
                vst1q_u32(dst_ptr.add(i + 4), vaddw_high_u16(d1, p_lo));
                vst1q_u32(dst_ptr.add(i + 8), vaddw_u16(d2, vget_low_u16(p_hi)));
                vst1q_u32(dst_ptr.add(i + 12), vaddw_high_u16(d3, p_hi));
                i += 16;
            }
        }
        let c = coeff as u32;
        while i < len {
            dst[i] += c * (src[i].value() as u32);
            i += 1;
        }
    }

    #[inline]
    pub fn ct_row_elim(dst: &mut [Fp], factor: Fp, piv: &[Fp]) {
        let len = dst.len();
        assert_eq!(len, piv.len());
        // dst[j] - factor * piv[j] == dst[j] + (-factor) * piv[j] (mod 251)
        // Each sum <= 250 + 250*250 = 62750 < 2^16 -> exact u16 NEON Barrett!
        let neg_f = (-factor).value();
        let dst_ptr = dst.as_mut_ptr() as *mut u8;
        let piv_ptr = piv.as_ptr() as *const u8;
        let mut i = 0usize;
        unsafe {
            let vf_lo = vdup_n_u8(neg_f);
            let vf_q = vdupq_n_u8(neg_f);
            while i + 16 <= len {
                let vd = vld1q_u8(dst_ptr.add(i));
                let vp = vld1q_u8(piv_ptr.add(i));
                let d_lo = vmovl_u8(vget_low_u8(vd));
                let d_hi = vmovl_high_u8(vd);
                let s_lo = vmlal_u8(d_lo, vget_low_u8(vp), vf_lo);
                let s_hi = vmlal_high_u8(d_hi, vp, vf_q);
                let r_lo = barrett_u16x8_mod251(s_lo);
                let r_hi = barrett_u16x8_mod251(s_hi);
                let res = vcombine_u8(vmovn_u16(r_lo), vmovn_u16(r_hi));
                vst1q_u8(dst_ptr.add(i), res);
                i += 16;
            }
        }
        while i < len {
            dst[i] -= factor * piv[i];
            i += 1;
        }
    }

    #[inline]
    pub fn ct_elim_or_write(dst: &mut [Fp], eff_factor: Fp, piv: &[Fp], pm: u8) {
        let len = dst.len();
        assert_eq!(len, piv.len());
        let neg_f = (-eff_factor).value();
        let dst_ptr = dst.as_mut_ptr() as *mut u8;
        let piv_ptr = piv.as_ptr() as *const u8;
        let mut i = 0usize;
        unsafe {
            let vf_lo = vdup_n_u8(neg_f);
            let vf_q = vdupq_n_u8(neg_f);
            let vpm = vdupq_n_u8(pm);
            while i + 16 <= len {
                let vd = vld1q_u8(dst_ptr.add(i));
                let vp = vld1q_u8(piv_ptr.add(i));
                let d_lo = vmovl_u8(vget_low_u8(vd));
                let d_hi = vmovl_high_u8(vd);
                let s_lo = vmlal_u8(d_lo, vget_low_u8(vp), vf_lo);
                let s_hi = vmlal_high_u8(d_hi, vp, vf_q);
                let r_lo = barrett_u16x8_mod251(s_lo);
                let r_hi = barrett_u16x8_mod251(s_hi);
                let elim = vcombine_u8(vmovn_u16(r_lo), vmovn_u16(r_hi));
                let res = vbslq_u8(vpm, vp, elim);
                vst1q_u8(dst_ptr.add(i), res);
                i += 16;
            }
        }
        while i < len {
            let elim = dst[i] - eff_factor * piv[i];
            dst[i] = Fp::ct_select(piv[i], elim, pm);
            i += 1;
        }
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

#[cfg(all(target_arch = "x86_64", any(feature = "std", target_feature = "avx2")))]
mod avx2 {
    use core::arch::x86_64::*;
    use crate::field::Fp;

    /// Vectorized `u16` Barrett reduction mod 251 for 16 lanes (`s <= 62750`).
    /// Uses `_mm256_mulhi_epu16(s, 261)` (`(s * 261) >> 16`) + ONE branchless subtraction,
    /// matching Lean Theorem 32 (`barrett_u16_exact`).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn barrett_u16x16_mod251(s: __m256i) -> __m256i {
        let v261 = _mm256_set1_epi16(261);
        let v251 = _mm256_set1_epi16(251);
        let q = _mm256_mulhi_epu16(s, v261);
        let r = _mm256_sub_epi16(s, _mm256_mullo_epi16(q, v251));
        let ge = _mm256_cmpeq_epi16(_mm256_max_epu16(r, v251), r);
        _mm256_sub_epi16(r, _mm256_and_si256(ge, v251))
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_fp(a: &[Fp], b: &[Fp]) -> Fp {
        let len = a.len();
        assert_eq!(len, b.len());
        let a_ptr = a.as_ptr() as *const u8;
        let b_ptr = b.as_ptr() as *const u8;
        let mut i = 0usize;
        let mut total: u64 = 0;
        // Chunk every 65,536 elements (<= 4.096B < u32::MAX) so arbitrary-length slices never wrap u32.
        while i < len {
            let chunk_end = core::cmp::min(len, i + 65_536);
            let mut acc: u32 = unsafe {
                let mut vacc = _mm256_setzero_si256();
                while i + 16 <= chunk_end {
                    let va8 = _mm_loadu_si128(a_ptr.add(i) as *const __m128i);
                    let vb8 = _mm_loadu_si128(b_ptr.add(i) as *const __m128i);
                    let va16 = _mm256_cvtepu8_epi16(va8);
                    let vb16 = _mm256_cvtepu8_epi16(vb8);
                    let prod = _mm256_madd_epi16(va16, vb16);
                    vacc = _mm256_add_epi32(vacc, prod);
                    i += 16;
                }
                let lo = _mm256_castsi256_si128(vacc);
                let hi = _mm256_extracti128_si256::<1>(vacc);
                let s4 = _mm_add_epi32(lo, hi);
                let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
                let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
                _mm_cvtsi128_si32(s1) as u32
            };
            while i < chunk_end {
                acc += (a[i].value() as u32) * (b[i].value() as u32);
                i += 1;
            }
            total += acc as u64;
        }
        Fp::from_u64(total)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn axpy_u32(dst: &mut [u32], coeff: u8, src: &[Fp]) {
        let len = dst.len();
        assert_eq!(len, src.len());
        let src_ptr = src.as_ptr() as *const u8;
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        unsafe {
            let vc = _mm256_set1_epi32(coeff as i32);
            while i + 8 <= len {
                let s8 = _mm_loadl_epi64(src_ptr.add(i) as *const __m128i);
                let s32 = _mm256_cvtepu8_epi32(s8);
                let prod = _mm256_mullo_epi32(s32, vc);
                let d32 = _mm256_loadu_si256(dst_ptr.add(i) as *const __m256i);
                _mm256_storeu_si256(dst_ptr.add(i) as *mut __m256i, _mm256_add_epi32(d32, prod));
                i += 8;
            }
        }
        let c = coeff as u32;
        while i < len {
            dst[i] += c * (src[i].value() as u32);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn ct_row_elim(dst: &mut [Fp], factor: Fp, piv: &[Fp]) {
        let len = dst.len();
        assert_eq!(len, piv.len());
        let neg_f = (-factor).value();
        let dst_ptr = dst.as_mut_ptr() as *mut u8;
        let piv_ptr = piv.as_ptr() as *const u8;
        let mut i = 0usize;
        unsafe {
            let vf = _mm256_set1_epi16(neg_f as i16);
            while i + 16 <= len {
                let vd8 = _mm_loadu_si128(dst_ptr.add(i) as *const __m128i);
                let vp8 = _mm_loadu_si128(piv_ptr.add(i) as *const __m128i);
                let vd16 = _mm256_cvtepu8_epi16(vd8);
                let vp16 = _mm256_cvtepu8_epi16(vp8);
                let s = _mm256_add_epi16(vd16, _mm256_mullo_epi16(vp16, vf));
                let r = barrett_u16x16_mod251(s);
                let packed = _mm_packus_epi16(
                    _mm256_castsi256_si128(r),
                    _mm256_extracti128_si256::<1>(r),
                );
                _mm_storeu_si128(dst_ptr.add(i) as *mut __m128i, packed);
                i += 16;
            }
        }
        while i < len {
            dst[i] -= factor * piv[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn ct_elim_or_write(dst: &mut [Fp], eff_factor: Fp, piv: &[Fp], pm: u8) {
        let len = dst.len();
        assert_eq!(len, piv.len());
        let neg_f = (-eff_factor).value();
        let dst_ptr = dst.as_mut_ptr() as *mut u8;
        let piv_ptr = piv.as_ptr() as *const u8;
        let mut i = 0usize;
        unsafe {
            let vf = _mm256_set1_epi16(neg_f as i16);
            let vpm = _mm_set1_epi8(pm as i8);
            while i + 16 <= len {
                let vd8 = _mm_loadu_si128(dst_ptr.add(i) as *const __m128i);
                let vp8 = _mm_loadu_si128(piv_ptr.add(i) as *const __m128i);
                let vd16 = _mm256_cvtepu8_epi16(vd8);
                let vp16 = _mm256_cvtepu8_epi16(vp8);
                let s = _mm256_add_epi16(vd16, _mm256_mullo_epi16(vp16, vf));
                let r = barrett_u16x16_mod251(s);
                let elim = _mm_packus_epi16(
                    _mm256_castsi256_si128(r),
                    _mm256_extracti128_si256::<1>(r),
                );
                let res = _mm_or_si128(_mm_and_si128(vpm, vp8), _mm_andnot_si128(vpm, elim));
                _mm_storeu_si128(dst_ptr.add(i) as *mut __m128i, res);
                i += 16;
            }
        }
        while i < len {
            let elim = dst[i] - eff_factor * piv[i];
            dst[i] = Fp::ct_select(piv[i], elim, pm);
            i += 1;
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

#[inline]
pub fn dot_fp(a: &[Fp], b: &[Fp]) -> Fp {
    #[cfg(target_arch = "aarch64")]
    {
        neon::dot_fp(a, b)
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { avx2::dot_fp(a, b) };
        }
        #[cfg(all(not(feature = "std"), target_feature = "avx2"))]
        return unsafe { avx2::dot_fp(a, b) };
        dot_fp_scalar(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_fp_scalar(a, b)
    }
}

#[inline]
pub fn axpy_u32(dst: &mut [u32], coeff: u8, src: &[Fp]) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::axpy_u32(dst, coeff, src)
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::axpy_u32(dst, coeff, src) };
            return;
        }
        #[cfg(all(not(feature = "std"), target_feature = "avx2"))]
        {
            unsafe { avx2::axpy_u32(dst, coeff, src) };
            return;
        }
        axpy_u32_scalar(dst, coeff, src)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        axpy_u32_scalar(dst, coeff, src)
    }
}

#[inline]
pub fn ct_row_elim(dst: &mut [Fp], factor: Fp, piv: &[Fp]) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::ct_row_elim(dst, factor, piv)
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::ct_row_elim(dst, factor, piv) };
            return;
        }
        #[cfg(all(not(feature = "std"), target_feature = "avx2"))]
        {
            unsafe { avx2::ct_row_elim(dst, factor, piv) };
            return;
        }
        ct_row_elim_scalar(dst, factor, piv)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        ct_row_elim_scalar(dst, factor, piv)
    }
}

#[inline]
pub fn ct_elim_or_write(dst: &mut [Fp], eff_factor: Fp, piv: &[Fp], pm: u8) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::ct_elim_or_write(dst, eff_factor, piv, pm)
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "std")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::ct_elim_or_write(dst, eff_factor, piv, pm) };
            return;
        }
        #[cfg(all(not(feature = "std"), target_feature = "avx2"))]
        {
            unsafe { avx2::ct_elim_or_write(dst, eff_factor, piv, pm) };
            return;
        }
        ct_elim_or_write_scalar(dst, eff_factor, piv, pm)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        ct_elim_or_write_scalar(dst, eff_factor, piv, pm)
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
        #[cfg(feature = "std")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::ct_cswap_slice(a, b, mask) };
            return;
        }
        #[cfg(all(not(feature = "std"), target_feature = "avx2"))]
        {
            unsafe { avx2::ct_cswap_slice(a, b, mask) };
            return;
        }
        ct_cswap_slice_scalar(a, b, mask)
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
        #[cfg(feature = "std")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { avx2::ct_select_into(dst, if_true, mask) };
            return;
        }
        #[cfg(all(not(feature = "std"), target_feature = "avx2"))]
        {
            unsafe { avx2::ct_select_into(dst, if_true, mask) };
            return;
        }
        ct_select_into_scalar(dst, if_true, mask)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        ct_select_into_scalar(dst, if_true, mask)
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::xof::Shake256;
    use alloc::vec;

    /// Bit-exact differential verification of EVERY NEON SIMD kernel against scalar reference
    /// across tail-misaligned lengths (1, 15, 16, 17, 56, 112, 168, 288) and extreme values (0, 250).
    #[test]
    fn test_simd_bit_exact_against_scalar() {
        let mut xof = Shake256::new();
        xof.update(b"simd-differential-test");

        for &len in &[1usize, 7, 15, 16, 17, 31, 32, 33, 56, 112, 168, 288] {
            let mut a = vec![Fp::ZERO; len];
            let mut b = vec![Fp::ZERO; len];
            xof.squeeze_fp_public(&mut a);
            xof.squeeze_fp_public(&mut b);

            // 1. dot_fp
            assert_eq!(dot_fp(&a, &b), dot_fp_scalar(&a, &b));

            // 2. axpy_u32
            let mut acc_simd = vec![12345u32; len];
            let mut acc_scal = acc_simd.clone();
            for coeff in [0u8, 1, 127, 250] {
                axpy_u32(&mut acc_simd, coeff, &a);
                axpy_u32_scalar(&mut acc_scal, coeff, &a);
                assert_eq!(acc_simd, acc_scal);
            }

            // 3. ct_row_elim (including max product 250 * 250 + 250 = 62750!)
            for f_val in [0u8, 1, 2, 125, 250] {
                let f = Fp::new_checked(f_val);
                let mut d_simd = a.clone();
                let mut d_scal = a.clone();
                ct_row_elim(&mut d_simd, f, &b);
                ct_row_elim_scalar(&mut d_scal, f, &b);
                assert_eq!(d_simd, d_scal, "ct_row_elim mismatch len={len} f={f_val}");
            }

            // 4. ct_elim_or_write
            for &pm in &[0x00u8, 0xFFu8] {
                let f = Fp::new_checked(250);
                let mut d_simd = a.clone();
                let mut d_scal = a.clone();
                ct_elim_or_write(&mut d_simd, f, &b, pm);
                ct_elim_or_write_scalar(&mut d_scal, f, &b, pm);
                assert_eq!(d_simd, d_scal);
            }

            // 5. ct_cswap_slice & ct_select_into
            for &mask in &[0x00u8, 0xFFu8] {
                let (mut a1, mut b1) = (a.clone(), b.clone());
                let (mut a2, mut b2) = (a.clone(), b.clone());
                ct_cswap_slice(&mut a1, &mut b1, mask);
                ct_cswap_slice_scalar(&mut a2, &mut b2, mask);
                assert_eq!(a1, a2);
                assert_eq!(b1, b2);

                let mut s1 = a.clone();
                let mut s2 = a.clone();
                ct_select_into(&mut s1, &b, mask);
                ct_select_into_scalar(&mut s2, &b, mask);
                assert_eq!(s1, s2);
            }
        }

        // Exhaustive worst-case check: every pair (dst=250, factor=1..250, piv=250) -> s up to 62750
        let dst_max = vec![Fp::new_checked(250); 32];
        let piv_max = vec![Fp::new_checked(250); 32];
        for f_val in 0..251u8 {
            let f = Fp::new_checked(f_val);
            let mut d1 = dst_max.clone();
            let mut d2 = dst_max.clone();
            ct_row_elim(&mut d1, f, &piv_max);
            ct_row_elim_scalar(&mut d2, f, &piv_max);
            assert_eq!(d1, d2);
        }
    }

    #[test]
    fn test_simd_dot_fp_no_u32_overflow_long_slices() {
        // 70,000 * 250 * 250 = 4,375,000,000 > u32::MAX (4,294,967,295): must match u64 scalar!
        let a = vec![Fp::new_checked(250); 70_000];
        let b = vec![Fp::new_checked(250); 70_000];
        assert_eq!(dot_fp(&a, &b), dot_fp_scalar(&a, &b));
    }

    #[test]
    #[should_panic]
    fn test_simd_mismatched_lengths_panics_safely() {
        let mut a = vec![Fp::ONE; 32];
        let mut b = vec![Fp::ONE; 16];
        ct_cswap_slice(&mut a, &mut b, 0xFF);
    }
}
