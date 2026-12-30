//! The finite field GF(2^8) = F_2\[x\] / (x^8 + x^4 + x^3 + x + 1) (`0x11B`, the AES polynomial),
//! one byte per element.
//!
//! Every byte is an element, so decoding never fails and sampling is a plain XOF squeeze.
//! Addition and subtraction are XOR, negation is the identity. Multiplication is a carry-less
//! product computed with masked 32-bit integer multiplies (BearSSL's "holes" technique), followed
//! by a fixed two-step reduction: no table, no branch and no 64-bit multiply, so it is constant
//! time on every target with a hardware 32-bit multiply, including Cortex-M3 (single-cycle
//! `MUL`). RISC-V cores without the M extension would turn each `*` into a call to the
//! variable-time `__mulsi3` loop; there [`clmul8`] is eight masked shift-and-XOR steps instead.
//! The vector kernels in `simd.rs` use register shuffles (`TBL`, `PSHUFB`) or `GF2P8MULB`.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// The reduction polynomial `x^8 + x^4 + x^3 + x + 1`.
pub const POLY: u32 = 0x11B;

/// Number of field elements.
pub const ORDER: u32 = 256;

/// Element of GF(2^8). Every `u8` is a valid element.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Fp(u8);

/// Carry-less product of two bytes (degree <= 14).
///
/// Each operand is split into four bit classes (`x & 0x11`, `x & 0x22`, `x & 0x44`, `x & 0x88`);
/// the integer product of two classes has its bits only at positions of one class, and at most
/// two bit pairs land on any position, so the carries go to positions of other classes, which
/// the final masks drop. The 16 multiplies are 32-bit (`MUL` on Cortex-M3: one cycle,
/// data-independent) and wrapping, so debug builds do not add an overflow check (a `UMULL` on
/// 32-bit Arm, variable-time on Cortex-M3).
#[cfg(not(all(any(target_arch = "riscv32", target_arch = "riscv64"), not(target_feature = "m"))))]
#[inline]
pub const fn clmul8(a: u8, b: u8) -> u16 {
    let (a, b) = (a as u32, b as u32);
    let (a0, a1, a2, a3) = (a & 0x11, a & 0x22, a & 0x44, a & 0x88);
    let (b0, b1, b2, b3) = (b & 0x11, b & 0x22, b & 0x44, b & 0x88);
    let z0 = a0.wrapping_mul(b0) ^ a1.wrapping_mul(b3) ^ a2.wrapping_mul(b2) ^ a3.wrapping_mul(b1);
    let z1 = a0.wrapping_mul(b1) ^ a1.wrapping_mul(b0) ^ a2.wrapping_mul(b3) ^ a3.wrapping_mul(b2);
    let z2 = a0.wrapping_mul(b2) ^ a1.wrapping_mul(b1) ^ a2.wrapping_mul(b0) ^ a3.wrapping_mul(b3);
    let z3 = a0.wrapping_mul(b3) ^ a1.wrapping_mul(b2) ^ a2.wrapping_mul(b1) ^ a3.wrapping_mul(b0);
    ((z0 & 0x1111) | (z1 & 0x2222) | (z2 & 0x4444) | (z3 & 0x8888)) as u16
}

/// Carry-less product of two bytes (degree <= 14), RISC-V without the M extension: eight masked
/// shift-and-XOR steps. The masks go through `black_box`, so LLVM cannot turn `x & -(bit)` into
/// a select, which RISC-V without Zicond would lower to a branch.
#[cfg(all(any(target_arch = "riscv32", target_arch = "riscv64"), not(target_feature = "m")))]
#[inline]
pub const fn clmul8(a: u8, b: u8) -> u16 {
    let (a, b) = (a as u32, b as u32);
    let mut r = 0u32;
    let mut i = 0;
    while i < 8 {
        let mask = core::hint::black_box(0u32.wrapping_sub((b >> i) & 1));
        r ^= (a << i) & mask;
        i += 1;
    }
    r as u16
}

/// Reduce a polynomial of degree <= 14 modulo `POLY`: two folds of the high byte
/// (`x^8 = x^4 + x^3 + x + 1`), shifts and XORs only.
#[inline]
pub const fn reduce15(x: u16) -> u8 {
    let x = x as u32;
    let h = x >> 8;
    let x = (x & 0xFF) ^ h ^ (h << 1) ^ (h << 3) ^ (h << 4);
    let h = x >> 8;
    ((x & 0xFF) ^ h ^ (h << 1) ^ (h << 3) ^ (h << 4)) as u8
}

impl Fp {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    /// The element with byte encoding `v` (every byte is canonical).
    #[inline(always)]
    pub const fn new(v: u8) -> Self {
        Self(v)
    }

    #[inline(always)]
    pub const fn value(self) -> u8 {
        self.0
    }

    /// View a byte slice as field elements (every byte is an element; `Fp` is `repr(transparent)`).
    #[inline(always)]
    pub fn slice_from_bytes(b: &[u8]) -> &[Fp] {
        // SAFETY: `Fp` is `repr(transparent)` over `u8` and every `u8` is a valid `Fp`.
        unsafe { core::slice::from_raw_parts(b.as_ptr() as *const Fp, b.len()) }
    }

    /// Mutable view of a byte slice as field elements.
    #[inline(always)]
    pub fn slice_from_bytes_mut(b: &mut [u8]) -> &mut [Fp] {
        // SAFETY: as in `slice_from_bytes`; both views have the same validity invariant.
        unsafe { core::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut Fp, b.len()) }
    }

    /// View field elements as their byte encodings.
    #[inline(always)]
    pub fn slice_as_bytes(x: &[Fp]) -> &[u8] {
        // SAFETY: `Fp` is `repr(transparent)` over `u8`.
        unsafe { core::slice::from_raw_parts(x.as_ptr() as *const u8, x.len()) }
    }

    /// Mutable view of field elements as bytes (every byte written back is a valid element).
    #[inline(always)]
    pub fn slice_as_bytes_mut(x: &mut [Fp]) -> &mut [u8] {
        // SAFETY: `Fp` is `repr(transparent)` over `u8` and every `u8` is a valid `Fp`.
        unsafe { core::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, x.len()) }
    }

    /// Constant-time check for zero: returns `0xFF` if zero, `0x00` if nonzero.
    #[inline]
    pub const fn ct_is_zero_mask(self) -> u8 {
        let v = self.0 as u16;
        // (v - 1) >> 8 is 0xFF when v == 0, and 0x00 when 1 <= v <= 255
        (v.wrapping_sub(1) >> 8) as u8
    }

    /// Constant-time check for nonzero: returns `0xFF` if nonzero, `0x00` if zero.
    #[inline]
    pub const fn ct_is_nonzero_mask(self) -> u8 {
        !self.ct_is_zero_mask()
    }

    /// Constant-time conditional select: returns `a` if `mask == 0xFF`, `b` if `mask == 0x00`.
    #[inline]
    pub const fn ct_select(a: Self, b: Self, mask: u8) -> Self {
        Self((a.0 & mask) | (b.0 & !mask))
    }

    /// Constant-time multiplicative inverse `self^254` (fixed square-and-multiply chain,
    /// 13 multiplications, no branch). Returns `Fp::ZERO` for `Fp::ZERO`.
    #[inline]
    pub const fn inv(self) -> Self {
        // 254 = 2 + 4 + ... + 128
        let mut sq = self.mul_const(self); // x^2
        let mut acc = sq;
        let mut i = 0;
        while i < 6 {
            sq = sq.mul_const(sq);
            acc = acc.mul_const(sq);
            i += 1;
        }
        acc
    }

    #[inline(always)]
    pub const fn add_const(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }

    #[inline(always)]
    pub const fn sub_const(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }

    /// Characteristic 2: `-x == x`.
    #[inline(always)]
    pub const fn neg_const(self) -> Self {
        self
    }

    /// Constant-time product (see [`clmul8`] and [`reduce15`]).
    #[inline]
    pub const fn mul_const(self, rhs: Self) -> Self {
        Self(reduce15(clmul8(self.0, rhs.0)))
    }
}

impl Add for Fp {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.add_const(rhs)
    }
}

impl AddAssign for Fp {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.add_const(rhs);
    }
}

impl Sub for Fp {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.sub_const(rhs)
    }
}

impl SubAssign for Fp {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.sub_const(rhs);
    }
}

impl Neg for Fp {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self
    }
}

impl Mul for Fp {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_const(rhs)
    }
}

impl MulAssign for Fp {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_const(rhs);
    }
}

/// Constant-time byte-slice equality.
#[inline]
pub fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    // Opaque to LLVM, so the accumulate loop cannot be turned into an early exit on the first
    // differing byte (e.g. when inlined into the DEM tag check `if valid`).
    crate::ct::opaque(diff) == 0
}

/// Constant-time selection between two 32-byte arrays using an explicit `0x00`/`0xFF` mask.
/// Passes the mask through `ct::opaque` so LLVM cannot turn the selection into a branch.
#[inline]
pub fn ct_select_32_mask(if_true: &[u8; 32], if_false: &[u8; 32], mask: u8) -> [u8; 32] {
    let m = crate::ct::opaque(mask);
    let inv_m = !m;
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = (if_true[i] & m) | (if_false[i] & inv_m);
    }
    out
}

/// Constant-time selection between two 32-byte arrays from a `bool`.
#[inline]
pub fn ct_select_32(if_true: &[u8; 32], if_false: &[u8; 32], cond: bool) -> [u8; 32] {
    let mask = 0u8.wrapping_sub(crate::ct::opaque(cond) as u8);
    ct_select_32_mask(if_true, if_false, mask)
}

/// Constant-time mapping of a uniform `u64` to a uniform nonzero element:
/// `(x mod 255) + 1` without division (total variation distance < 255 / 2^64 < 2^-56).
/// Since `256 = 1 (mod 255)`, `x mod 255` is the byte sum of `x` folded twice.
#[inline]
pub const fn ct_nonzero_fp_from_u64(x: u64) -> Fp {
    let mut s = 0u32;
    let mut i = 0;
    while i < 8 {
        s += ((x >> (8 * i)) & 0xFF) as u32; // <= 2040
        i += 1;
    }
    let s = (s & 0xFF) + (s >> 8); // <= 262
    let s = (s & 0xFF) + (s >> 8); // <= 255
    // map 255 to 0 (constant time)
    let d = s.wrapping_sub(255);
    let keep = 0u32.wrapping_sub(d >> 31); // all ones iff s < 255
    let r = (s & keep) | (d & !keep);
    Fp::new((r as u8) + 1)
}

/// Securely zeroize a slice of bytes using volatile writes + compiler fence.
#[inline]
pub fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        unsafe { core::ptr::write_volatile(b, 0u8) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Securely zeroize a slice of `u32` accumulators using volatile writes + compiler fence.
#[inline]
pub fn zeroize_u32(buf: &mut [u32]) {
    for x in buf.iter_mut() {
        unsafe { core::ptr::write_volatile(x, 0u32) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Securely zeroize a slice of `u64` state words using volatile writes + compiler fence.
#[inline]
pub fn zeroize_u64(buf: &mut [u64]) {
    for x in buf.iter_mut() {
        unsafe { core::ptr::write_volatile(x, 0u64) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Securely zeroize a slice of `Fp` field elements using volatile writes + compiler fence.
#[inline]
pub fn zeroize_fp(buf: &mut [Fp]) {
    for x in buf.iter_mut() {
        unsafe { core::ptr::write_volatile(x, Fp::ZERO) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// Heap byte buffer that automatically zeroizes its contents on `Drop` and redacts `Debug`.
#[cfg(feature = "alloc")]
#[derive(Clone, PartialEq, Eq)]
pub struct ZeroizingBytes(Vec<u8>);

#[cfg(feature = "alloc")]
impl ZeroizingBytes {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[cfg(feature = "alloc")]
impl core::ops::Deref for ZeroizingBytes {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

#[cfg(feature = "alloc")]
impl core::fmt::Debug for ZeroizingBytes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "ZeroizingBytes([REDACTED; {} bytes])", self.0.len())
    }
}

#[cfg(feature = "alloc")]
impl Drop for ZeroizingBytes {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

/// 256-bit KEM shared secret wrapped for automatic volatile zeroization on `Drop`,
/// constant-time equality (`ct_eq_bytes`), redacted `Debug`, and `#[must_use]` safety.
///
/// Intentionally non-`Copy` and non-`Clone` to prevent accidental unzeroized copies.
#[must_use = "BiVine-KEM shared secrets must be used or explicitly dropped"]
pub struct SharedSecret([u8; 32]);

impl SharedSecret {
    #[inline]
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl AsRef<[u8]> for SharedSecret {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl PartialEq for SharedSecret {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        ct_eq_bytes(&self.0, &other.0)
    }
}

impl Eq for SharedSecret {}

impl PartialEq<[u8; 32]> for SharedSecret {
    #[inline]
    fn eq(&self, other: &[u8; 32]) -> bool {
        ct_eq_bytes(&self.0, other)
    }
}

impl PartialEq<SharedSecret> for [u8; 32] {
    #[inline]
    fn eq(&self, other: &SharedSecret) -> bool {
        ct_eq_bytes(self, &other.0)
    }
}

impl core::fmt::Debug for SharedSecret {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SharedSecret([REDACTED])")
    }
}

impl Drop for SharedSecret {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shift-and-add reference with branches (tests only).
    fn mul_ref(mut a: u8, mut b: u8) -> u8 {
        let mut p = 0u8;
        while b != 0 {
            if b & 1 != 0 {
                p ^= a;
            }
            let hi = a & 0x80;
            a <<= 1;
            if hi != 0 {
                a ^= 0x1B;
            }
            b >>= 1;
        }
        p
    }

    #[test]
    fn test_exhaustive_field_axioms() {
        assert_eq!(Fp::ZERO.inv(), Fp::ZERO);
        for a in 0..=255u8 {
            let fa = Fp::new(a);
            assert_eq!((fa + (-fa)).value(), 0);
            assert_eq!(fa * Fp::ONE, fa);
            if a != 0 {
                assert_eq!((fa * fa.inv()).value(), 1, "inv failed for {a}");
            }
            for b in 0..=255u8 {
                let fb = Fp::new(b);
                assert_eq!((fa + fb).value(), a ^ b);
                assert_eq!((fa - fb).value(), a ^ b);
                assert_eq!((fa * fb).value(), mul_ref(a, b), "mul {a} {b}");
            }
        }
        // AES test value: {57} * {83} = {c1} (FIPS 197, Section 4.2)
        assert_eq!((Fp::new(0x57) * Fp::new(0x83)).value(), 0xC1);
    }

    #[test]
    fn test_clmul_and_reduce() {
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                let mut r = 0u16;
                for i in 0..8 {
                    if (b >> i) & 1 == 1 {
                        r ^= (a as u16) << i;
                    }
                }
                assert_eq!(clmul8(a, b), r);
            }
        }
        for x in 0..(1u32 << 15) {
            let mut y = x;
            for i in (8..15).rev() {
                if (y >> i) & 1 == 1 {
                    y ^= POLY << (i - 8);
                }
            }
            assert_eq!(reduce15(x as u16) as u32, y);
        }
    }

    #[test]
    fn test_nonzero_sampler() {
        for x in [0u64, 1, 254, 255, 256, 0xFF, 0xFFFF, 1 << 32, u64::MAX, u64::MAX - 1, 0x0123_4567_89AB_CDEF] {
            assert_eq!(ct_nonzero_fp_from_u64(x).value() as u64, (x % 255) + 1, "x = {x:#x}");
        }
        let mut st = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..(1 << 16) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            assert_eq!(ct_nonzero_fp_from_u64(st).value() as u64, (st % 255) + 1);
        }
    }
}
