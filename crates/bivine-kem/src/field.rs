//! Strongly-typed finite field F_251 arithmetic with constant-time operations.
//!
//! Q = 251 is the largest prime fitting in a single byte (`u8`).
//! Every arithmetic operation is constant-time (no secret-dependent branches or
//! lookup tables) and overflow-free.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

pub const Q: u32 = 251;
pub const Q_U8: u8 = 251;
pub const Q_U64: u64 = 251;

/// Element of the prime field F_251, always reduced to `0..251`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Fp(u8);

impl Fp {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    /// Construct from a canonical representative `v < 251`.
    #[inline]
    pub fn from_canonical(v: u8) -> Option<Self> {
        if v < Q_U8 {
            Some(Self(v))
        } else {
            None
        }
    }

    /// Construct from bits that are already a canonical value (used only by `ct::opaque`,
    /// which returns the bits it was given).
    #[inline(always)]
    pub(crate) const fn from_canonical_unchecked(v: u8) -> Self {
        Self(v)
    }

    /// Construct directly from a canonical `v < 251` (panics if `v >= 251`, in all build profiles).
    #[inline]
    pub const fn new_checked(v: u8) -> Self {
        assert!(v < Q_U8, "Fp value out of range (>= 251)");
        Self(v)
    }

    /// Reduce a `u32` modulo 251 in constant time. Exact for all `x: u32`.
    ///
    /// On 64-bit targets this is a 64-bit Barrett reduction (`Lean Theorem barrett_u32_exact`).
    /// On 32-bit targets it uses [`Self::from_u32_fold16`], which needs only 32x32->32-bit
    /// multiplies: a 64-bit product would compile to `UMULL`/`UMLAL`, whose latency on
    /// Cortex-M3 depends on the operand values (early termination), leaking secret data.
    #[inline]
    pub const fn from_u32(x: u32) -> Self {
        #[cfg(not(target_pointer_width = "64"))]
        {
            Self::from_u32_fold16(x)
        }
        #[cfg(target_pointer_width = "64")]
        {
            Self::from_u32_barrett64(x)
        }
    }

    /// 32-bit-only constant-time reduction mod 251 (exact for all `x: u32`;
    /// `Lean Theorem fold16_mod251_exact`). Uses `2^16 = 25 (mod 251)` to fold
    /// `x -> 25*hi + lo` three times (`x < 2^32 -> <= 1_703_910 -> <= 66_160 -> <= 65_560`), then a
    /// 16-bit Barrett step `q = (y * 261) >> 16` (`y * 261 < 2^25`) leaving `r` in `0..=501`, and
    /// two branchless conditional subtractions. Every multiply is by a small constant with a
    /// 32-bit result (`MUL`, single-cycle and data-independent on Cortex-M3).
    #[inline]
    pub const fn from_u32_fold16(x: u32) -> Self {
        let y1 = (x >> 16) * 25 + (x & 0xFFFF);
        let y2 = (y1 >> 16) * 25 + (y1 & 0xFFFF);
        let y3 = (y2 >> 16) * 25 + (y2 & 0xFFFF);
        let q = (y3 * 261) >> 16;
        let r = y3 - q * 251;
        let r1 = Self::csub_u32(r, 251);
        let r2 = Self::csub_u32(r1, 251);
        Self(r2 as u8)
    }

    /// 64-bit Barrett reduction mod 251 (exact for all `x: u32`; `Lean Theorem barrett_u32_exact`).
    #[inline]
    pub const fn from_u32_barrett64(x: u32) -> Self {
        // 2^32 / 251 = 17111423.49003984 -> use 64-bit product with ceil(2^32/251) or floor
        // Floor: m = floor(2^32 / 251) = 17111423.
        // Wait: for x up to u32::MAX, q = ((x as u64) * 17111423) >> 32 satisfies
        // floor(x/251) - 1 <= q <= floor(x/251), so r = x - q * 251 is in [0, 501].
        let q = ((x as u64) * 17_111_423u64) >> 32;
        let r = (x as u64) - q * Q_U64;
        // At most two conditional subtractions of 251 (constant-time)
        let r1 = Self::csub_u64(r, Q_U64);
        let r2 = Self::csub_u64(r1, Q_U64);
        Self(r2 as u8)
    }

    /// Reduce a `u64` modulo 251 in constant time.
    /// Exact for all `x <= 2^56` (e.g., dot products of up to 2^40 terms of 250*250)
    /// and folds high bits cleanly for full `u64`.
    #[inline]
    pub const fn from_u64(x: u64) -> Self {
        // 2^32 mod 251 = 4_294_967_296 mod 251 = 123.
        // Fold 64-bit x = hi * 2^32 + lo -> (hi_mod * 123 + lo_mod) mod 251.
        let lo = (x & 0xFFFF_FFFF) as u32;
        let hi = (x >> 32) as u32;
        let lo_r = Self::from_u32(lo).0 as u32;
        let hi_r = Self::from_u32(hi).0 as u32;
        Self::from_u32(lo_r + hi_r * 123)
    }

    /// Constant-time subtraction: returns `a - b` if `a >= b`, else `a`.
    #[inline]
    const fn csub_u64(a: u64, b: u64) -> u64 {
        let diff = a.wrapping_sub(b);
        // If a < b, high bit of diff is 1 (since a, b < 2^63).
        let borrow = diff >> 63;
        let mask = 0u64.wrapping_sub(borrow);
        diff.wrapping_add(b & mask)
    }

    /// Constant-time subtraction on `u32` (for small sums `< 2 * 251`).
    #[inline]
    const fn csub_u32(a: u32, b: u32) -> u32 {
        let diff = a.wrapping_sub(b);
        let borrow = diff >> 31;
        let mask = 0u32.wrapping_sub(borrow);
        diff.wrapping_add(b & mask)
    }

    #[inline]
    pub const fn value(self) -> u8 {
        self.0
    }

    /// Constant-time check for zero: returns `0xFF` if zero, `0x00` if nonzero.
    #[inline]
    pub const fn ct_is_zero_mask(self) -> u8 {
        let v = self.0 as u16;
        // (v - 1) >> 8 is 0xFF when v == 0, and 0x00 when 1 <= v <= 250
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

    /// Constant-time multiplicative inverse in F_251 via Fermat's Little Theorem:
    /// `self^249 mod 251`. Returns `Fp::ZERO` if `self == 0`.
    /// 249 = 0b1111_1001 -> short fixed addition chain (10 multiplications, zero branches).
    #[inline]
    pub const fn inv(self) -> Self {
        let x1 = self;
        let x2 = x1.mul_const(x1); // 2
        let x3 = x2.mul_const(x1); // 3
        let x6 = x3.mul_const(x3); // 6
        let x7 = x6.mul_const(x1); // 7
        let x14 = x7.mul_const(x7); // 14
        let x15 = x14.mul_const(x1); // 15
        let x30 = x15.mul_const(x15); // 30
        let x31 = x30.mul_const(x1); // 31
        let x62 = x31.mul_const(x31); // 62
        let x124 = x62.mul_const(x62); // 124
        let x248 = x124.mul_const(x124); // 248
        x248.mul_const(x1) // 249
    }

    #[inline]
    pub const fn add_const(self, rhs: Self) -> Self {
        let s = (self.0 as u32) + (rhs.0 as u32);
        Self(Self::csub_u32(s, Q) as u8)
    }

    #[inline]
    pub const fn sub_const(self, rhs: Self) -> Self {
        let s = (self.0 as u32) + Q - (rhs.0 as u32);
        Self(Self::csub_u32(s, Q) as u8)
    }

    #[inline]
    pub const fn neg_const(self) -> Self {
        let raw = Q_U8 - self.0;
        // If self == 0, raw == 251 -> map to 0 in constant time
        let mask = self.ct_is_nonzero_mask();
        Self(raw & mask)
    }

    #[inline]
    pub const fn mul_const(self, rhs: Self) -> Self {
        let p = (self.0 as u32) * (rhs.0 as u32);
        Self::from_u32(p)
    }
}

impl Add for Fp {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.add_const(rhs)
    }
}

impl AddAssign for Fp {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.add_const(rhs);
    }
}

impl Sub for Fp {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.sub_const(rhs)
    }
}

impl SubAssign for Fp {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.sub_const(rhs);
    }
}

impl Neg for Fp {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.neg_const()
    }
}

impl Mul for Fp {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_const(rhs)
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

/// Constant-time unbiased mapping of a uniform `u64` into `F_251 \ {0} = {1..=250}`.
/// Computes `(x mod 250) + 1` in constant time without hardware division
/// (total variation distance < 250 / 2^64 < 2^{-56}).
#[inline]
pub const fn ct_nonzero_fp_from_u64(x: u64) -> Fp {
    // 2^32 mod 250 = 4_294_967_296 mod 250 = 46.
    // Barrett mod 250 for u32: floor(2^32 / 250) = 17_179_869.
    let lo = (x & 0xFFFF_FFFF) as u32;
    let hi = (x >> 32) as u32;
    let lo_r = ct_mod250_u32(lo);
    let hi_r = ct_mod250_u32(hi);
    let r = ct_mod250_u32(lo_r + hi_r * 46);
    Fp::new_checked((r as u8) + 1)
}

#[inline]
const fn ct_mod250_u32(x: u32) -> u32 {
    #[cfg(not(target_pointer_width = "64"))]
    {
        ct_mod250_u32_fold16(x)
    }
    #[cfg(target_pointer_width = "64")]
    {
        ct_mod250_u32_barrett64(x)
    }
}

/// 32-bit-only constant-time reduction mod 250 (exact for all `x: u32`;
/// `Lean Theorem fold16_mod250_exact`), using `2^16 = 36 (mod 250)`:
/// `x -> 36*hi + lo` three times (`< 2_424_796 -> < 66_832 -> < 65_572`), then
/// `q = (y * 262) >> 16` (`y * 262 < 2^25`) leaving `r` in `0..=499`, and two conditional
/// subtractions. No 64-bit multiply (see `Fp::from_u32`).
#[cfg_attr(target_pointer_width = "64", allow(dead_code))]
#[inline]
pub(crate) const fn ct_mod250_u32_fold16(x: u32) -> u32 {
    let y1 = (x >> 16) * 36 + (x & 0xFFFF);
    let y2 = (y1 >> 16) * 36 + (y1 & 0xFFFF);
    let y3 = (y2 >> 16) * 36 + (y2 & 0xFFFF);
    let q = (y3 * 262) >> 16;
    let r = y3 - q * 250;
    let r1 = Fp::csub_u32(r, 250);
    Fp::csub_u32(r1, 250)
}

#[cfg_attr(not(target_pointer_width = "64"), allow(dead_code))]
#[inline]
pub(crate) const fn ct_mod250_u32_barrett64(x: u32) -> u32 {
    let q = ((x as u64) * 17_179_869u64) >> 32;
    let r = (x as u64) - q * 250u64;
    let r1 = Fp::csub_u64(r, 250u64);
    let r2 = Fp::csub_u64(r1, 250u64);
    r2 as u32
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

    #[test]
    fn test_exhaustive_field_axioms() {
        assert_eq!(Fp::ZERO.inv(), Fp::ZERO);
        for a in 0..Q_U8 {
            let fa = Fp::new_checked(a);
            assert_eq!((fa + (-fa)).value(), 0);
            if a != 0 {
                let inv = fa.inv();
                assert_eq!((fa * inv).value(), 1, "inv failed for {a}");
            }
            for b in 0..Q_U8 {
                let fb = Fp::new_checked(b);
                assert_eq!((fa + fb).value(), ((a as u32 + b as u32) % Q) as u8);
                assert_eq!((fa - fb).value(), ((a as u32 + Q - b as u32) % Q) as u8);
                assert_eq!((fa * fb).value(), ((a as u32 * b as u32) % Q) as u8);
            }
        }
    }

    #[test]
    fn test_barrett_edge_cases() {
        for x in [
            0u32,
            1,
            250,
            251,
            252,
            501,
            502,
            62500,
            1_000_000,
            u32::MAX - 1,
            u32::MAX,
        ] {
            assert_eq!(Fp::from_u32(x).value(), (x % Q) as u8);
        }
        for x in [
            0u64,
            250,
            251,
            1u64 << 32,
            (1u64 << 32) - 1,
            1u64 << 48,
            u64::MAX - 250,
            u64::MAX,
        ] {
            assert_eq!(Fp::from_u64(x).value(), (x % Q_U64) as u8);
            assert_eq!(ct_nonzero_fp_from_u64(x).value(), ((x % 250) + 1) as u8);
        }
    }
}

#[cfg(test)]
mod fold16_tests {
    use super::*;

    fn check(x: u32) {
        assert_eq!(Fp::from_u32_fold16(x).value() as u32, x % 251, "fold16 mod 251 at {x}");
        assert_eq!(Fp::from_u32_barrett64(x).value() as u32, x % 251, "barrett64 mod 251 at {x}");
        assert_eq!(ct_mod250_u32_fold16(x), x % 250, "fold16 mod 250 at {x}");
        assert_eq!(ct_mod250_u32_barrett64(x), x % 250, "barrett64 mod 250 at {x}");
    }

    /// Edge cases around every fold/Barrett boundary plus 2^20 pseudo-random inputs.
    #[test]
    fn test_32bit_only_reductions_match_modulo() {
        let edges = [0u32, 1, 249, 250, 251, 252, 500, 501, 502, 65_535, 65_536, 65_560, 65_561,
            66_160, 66_161, 1_703_909, 1_703_910, 1_703_911, u32::MAX - 1, u32::MAX];
        for &x in &edges {
            check(x);
        }
        for k in 0..32 {
            let p = 1u32 << k;
            for x in [p.wrapping_sub(1), p, p.wrapping_add(1)] {
                check(x);
            }
        }
        let mut st = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..(1 << 20) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            check(st as u32);
            check((st >> 32) as u32);
        }
    }

    /// Exhaustive over all 2^32 inputs (~10-30 s in release): `cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn test_32bit_only_reductions_exhaustive() {
        let mut x: u32 = 0;
        loop {
            assert_eq!(Fp::from_u32_fold16(x).value() as u32, x % 251);
            assert_eq!(ct_mod250_u32_fold16(x), x % 250);
            if x == u32::MAX {
                break;
            }
            x += 1;
        }
    }
}
