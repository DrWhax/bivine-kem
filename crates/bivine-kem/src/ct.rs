//! Optimization barriers for constant-time code, share separation and fault redundancy.
//!
//! [`opaque`] returns its argument unchanged, but the compiler can no longer see through it:
//! it cannot fold two computations of the same value into one (which would remove a fault
//! redundancy), cannot recombine masking shares across the barrier, and cannot turn a
//! mask-based selection back into a branch.
//!
//! `core::hint::black_box` is documented as best-effort only ("programs cannot rely on
//! `black_box` for correctness"). On targets with stable inline assembly, [`opaque`] instead
//! passes the value through an empty `asm!` block with an `inout` register operand. The block
//! is not marked `pure`, so LLVM must assume it has side effects: two barriers on the same
//! input are not merged, and the output is unknown to the optimizer. References go through
//! a pointer operand without `nomem`, which forces the pointee to be in memory before the
//! barrier and re-read after it. On other targets (e.g. `wasm32`) it falls back to
//! `black_box`.
//!
//! This is still not a formal guarantee about the generated machine code; the assembly and
//! binary fault-injection audits in `scripts/` check the compiled output.

use crate::field::Fp;

/// Values that can pass through an optimization barrier.
pub trait Opaque: Copy {
    /// Return `self` unchanged through an optimization barrier.
    fn opaque(self) -> Self;
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "x86",
    target_arch = "aarch64",
    target_arch = "arm",
    target_arch = "riscv32",
    target_arch = "riscv64"
))]
#[inline(always)]
fn opaque_u32(x: u32) -> u32 {
    // Pass a full register-width value so the operand needs no sub-register modifier.
    let mut w = x as usize;
    // SAFETY: empty assembly; reads and writes only the register holding `w`.
    unsafe { core::arch::asm!("/* {0} */", inout(reg) w, options(nomem, nostack, preserves_flags)) };
    w as u32
}

#[cfg(not(any(
    target_arch = "x86_64",
    target_arch = "x86",
    target_arch = "aarch64",
    target_arch = "arm",
    target_arch = "riscv32",
    target_arch = "riscv64"
)))]
#[inline(always)]
fn opaque_u32(x: u32) -> u32 {
    core::hint::black_box(x)
}

#[cfg(all(
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64")
))]
#[inline(always)]
fn opaque_u64(mut x: u64) -> u64 {
    // SAFETY: empty assembly; reads and writes only the register holding `x`.
    unsafe { core::arch::asm!("/* {0} */", inout(reg) x, options(nomem, nostack, preserves_flags)) };
    x
}

#[cfg(not(all(
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64")
)))]
#[inline(always)]
fn opaque_u64(x: u64) -> u64 {
    let lo = opaque_u32(x as u32) as u64;
    let hi = opaque_u32((x >> 32) as u32) as u64;
    lo | (hi << 32)
}

impl Opaque for u32 {
    #[inline(always)]
    fn opaque(self) -> Self {
        opaque_u32(self)
    }
}

impl Opaque for u8 {
    #[inline(always)]
    fn opaque(self) -> Self {
        opaque_u32(self as u32) as u8
    }
}

impl Opaque for u16 {
    #[inline(always)]
    fn opaque(self) -> Self {
        opaque_u32(self as u32) as u16
    }
}

impl Opaque for u64 {
    #[inline(always)]
    fn opaque(self) -> Self {
        opaque_u64(self)
    }
}

impl Opaque for usize {
    #[inline(always)]
    fn opaque(self) -> Self {
        opaque_u64(self as u64) as usize
    }
}

impl Opaque for bool {
    #[inline(always)]
    fn opaque(self) -> Self {
        opaque_u32(self as u32) & 1 == 1
    }
}

impl Opaque for Fp {
    #[inline(always)]
    fn opaque(self) -> Self {
        // Every byte is an element and the barrier returns the same bits.
        Fp::new(opaque_u32(self.value() as u32) as u8)
    }
}

impl<T: ?Sized> Opaque for &T {
    #[inline(always)]
    fn opaque(self) -> Self {
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv32",
            target_arch = "riscv64"
        ))]
        // SAFETY: empty assembly. Without `nomem` the compiler assumes it may read or write
        // through the pointer, so the pointee is stored before and re-read after the barrier.
        unsafe {
            core::arch::asm!("/* {0} */", in(reg) self as *const T as *const u8, options(nostack, preserves_flags));
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv32",
            target_arch = "riscv64"
        )))]
        let _ = core::hint::black_box(self);
        self
    }
}

impl<const N: usize> Opaque for [u8; N] {
    #[inline(always)]
    fn opaque(self) -> Self {
        let mut out = self;
        for b in out.iter_mut() {
            *b = opaque(*b);
        }
        out
    }
}

/// Return `x` unchanged through an optimization barrier (see the module documentation).
#[inline(always)]
pub fn opaque<T: Opaque>(x: T) -> T {
    x.opaque()
}


/// Data-independent timing (Arm `PSTATE.DIT`, FEAT_DIT) for the lifetime of the guard.
///
/// With DIT set, the architecture guarantees that the timing of the data-processing instructions
/// it lists does not depend on their operand values; on Apple M3 and later it also turns off the
/// data memory-dependent prefetcher (the GoFetch channel). The guard sets the bit and restores
/// the previous value when dropped, so guards nest. DIT is per thread, so worker threads take
/// their own guard.
///
/// The bit is set when the target has `dit` at compile time (every Apple aarch64 target) or, with
/// `std`, when run-time feature detection finds it. Elsewhere the guard does nothing (x86 has an
/// equivalent mode, DOITM, but only the kernel can set it).
#[must_use = "DIT is cleared again when the guard is dropped"]
pub struct DitGuard {
    #[cfg(target_arch = "aarch64")]
    prev: Option<u64>,
}

impl DitGuard {
    /// Set `PSTATE.DIT` (if available) until the guard is dropped.
    #[inline]
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            if dit_available() {
                let prev: u64;
                // SAFETY: FEAT_DIT is present (checked above) and DIT is writable at EL0. The
                // register is accessed by its encoding (S3_3_C4_C2_5), which every assembler
                // accepts. The write is not `nomem`, so it is also a compiler barrier: secret
                // memory operations cannot be moved above it.
                unsafe {
                    core::arch::asm!("mrs {0}, s3_3_c4_c2_5", out(reg) prev, options(nomem, nostack, preserves_flags));
                    core::arch::asm!("msr s3_3_c4_c2_5, {0}", in(reg) 1u64 << 24, options(nostack, preserves_flags));
                }
                return Self { prev: Some(prev) };
            }
            Self { prev: None }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self {}
        }
    }
}

impl Drop for DitGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_arch = "aarch64")]
        if let Some(prev) = self.prev {
            // SAFETY: as in `new`; restores the value read there.
            unsafe { core::arch::asm!("msr s3_3_c4_c2_5, {0}", in(reg) prev, options(nostack, preserves_flags)) };
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn dit_available() -> bool {
    #[cfg(target_feature = "dit")]
    {
        true
    }
    #[cfg(all(not(target_feature = "dit"), feature = "std"))]
    {
        std::arch::is_aarch64_feature_detected!("dit")
    }
    #[cfg(all(not(target_feature = "dit"), not(feature = "std")))]
    {
        false
    }
}

/// Whether `PSTATE.DIT` is set on this thread (`None` where it cannot be read).
pub fn dit_enabled() -> Option<bool> {
    #[cfg(target_arch = "aarch64")]
    {
        if dit_available() {
            let v: u64;
            // SAFETY: as in `DitGuard::new`.
            unsafe { core::arch::asm!("mrs {0}, s3_3_c4_c2_5", out(reg) v, options(nomem, nostack, preserves_flags)) };
            return Some(v & (1 << 24) != 0);
        }
        None
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_is_identity() {
        for x in [0u8, 1, 0x7F, 0x80, 0xFA, 0xFF] {
            assert_eq!(opaque(x), x);
        }
        for x in [0u64, 1, u64::MAX, 0x0123_4567_89AB_CDEF] {
            assert_eq!(opaque(x), x);
        }
        assert_eq!(opaque(usize::MAX), usize::MAX);
        assert!(opaque(true));
        assert!(!opaque(false));
        assert_eq!(opaque(Fp::new(250)), Fp::new(250));
        let a = [1u8, 2, 3];
        assert_eq!(opaque(&a[..]), &a[..]);
        assert_eq!(opaque([9u8; 4]), [9u8; 4]);
    }

    #[test]
    fn dit_guard_sets_and_restores() {
        let before = dit_enabled();
        {
            let _outer = DitGuard::new();
            if before.is_some() {
                assert_eq!(dit_enabled(), Some(true));
            }
            {
                let _inner = DitGuard::new();
                assert_eq!(dit_enabled(), before.map(|_| true));
            }
            // The inner guard restores the outer guard's state.
            assert_eq!(dit_enabled(), before.map(|_| true));
        }
        assert_eq!(dit_enabled(), before);
        // Every Apple aarch64 target has FEAT_DIT at compile time.
        #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
        assert!(before.is_some());
    }
}
