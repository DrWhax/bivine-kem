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


/// Data-independent timing for the lifetime of the guard: Arm `PSTATE.DIT` (FEAT_DIT) or Intel
/// `DOITM_U` (USER_DOITM).
///
/// With the mode set, the architecture guarantees that the timing of the data-processing
/// instructions it lists does not depend on their operand values; on Apple M3 and later DIT also
/// turns off the data memory-dependent prefetcher (the GoFetch channel). The guard sets the mode
/// and restores the previous value when dropped, so guards nest. The mode is per thread, so worker
/// threads take their own guard.
///
/// - **aarch64:** the bit is set when the target has `dit` at compile time (every Apple aarch64
///   target) or, with `std`, when run-time feature detection finds it.
/// - **x86-64:** on processors that enumerate USER_DOITM (`CPUID.(EAX=7,ECX=1):ECX[10]`, Intel's
///   USER_DOITM and SUP_DOITM specification, rev. 1.0, November 2026) the guard uses `RDDOITM`,
///   `SETDOITM` and `WRDOITM`, the user-mode instructions for `IA32_UARCH_MISC_CTL[DOITM_U]`. They
///   take effect only once the operating system sets `IA32_SPEC_CTRL[USER_DOITM_EN]` (they are
///   NOPs otherwise), so the first guard on a thread checks that `SETDOITM` actually set the bit.
///   On processors with only the older, kernel-controlled DOITM the guard does nothing.
/// - Elsewhere the guard does nothing.
#[must_use = "the timing mode is cleared again when the guard is dropped"]
pub struct DitGuard {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    prev: Option<u64>,
}

impl DitGuard {
    /// Set the data-independent timing mode (if available) until the guard is dropped.
    #[inline]
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        {
            if mode::available() {
                let prev = mode::read();
                mode::set();
                return Self { prev: Some(prev) };
            }
            Self { prev: None }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            Self {}
        }
    }
}

impl Drop for DitGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if let Some(prev) = self.prev {
            mode::write(prev);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod mode {
    const DIT: u64 = 1 << 24;

    #[inline]
    pub(super) fn available() -> bool {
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

    /// The raw `DIT` register (the bit is bit 24).
    #[inline]
    pub(super) fn read() -> u64 {
        let v: u64;
        // SAFETY: FEAT_DIT is present (callers check `available`) and DIT is readable at EL0. The
        // register is accessed by its encoding (S3_3_C4_C2_5), which every assembler accepts.
        unsafe { core::arch::asm!("mrs {0}, s3_3_c4_c2_5", out(reg) v, options(nomem, nostack, preserves_flags)) };
        v
    }

    #[inline]
    pub(super) fn set() {
        write(DIT);
    }

    #[inline]
    pub(super) fn write(v: u64) {
        // SAFETY: as in `read`; DIT is writable at EL0. Not `nomem`, so the write is also a
        // compiler barrier: secret memory operations cannot be moved across it.
        unsafe { core::arch::asm!("msr s3_3_c4_c2_5, {0}", in(reg) v, options(nostack, preserves_flags)) };
    }

    #[inline]
    pub(super) fn is_on(v: u64) -> bool {
        v & DIT != 0
    }
}

#[cfg(target_arch = "x86_64")]
mod mode {
    //! Intel USER_DOITM (specification rev. 1.0, document 370550-001). The instructions use
    //! legacy NOP encodings (`0F 1E` with a mandatory prefix), are written as bytes because
    //! assemblers do not know the mnemonics yet, and act as NOPs where the operating system has
    //! not enabled them, including on processors without the feature. They are still executed
    //! only after CPUID enumerates USER_DOITM: emulators need not follow the NOP rule (Rosetta 2
    //! raises SIGILL on them).
    use core::sync::atomic::{AtomicU8, Ordering};

    /// 0: not checked yet; 1: unavailable; 2: available.
    static STATE: AtomicU8 = AtomicU8::new(0);

    #[inline]
    pub(super) fn available() -> bool {
        match STATE.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let ok = detect();
                STATE.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }

    /// CPUID enumerates USER_DOITM and the operating system has enabled the instructions: on
    /// this thread, `SETDOITM` turns the bit on (then the previous value is restored).
    #[cold]
    fn detect() -> bool {
        if !enumerated() {
            return false;
        }
        let prev = read();
        set();
        let on = read() == 1;
        write(prev);
        on
    }

    /// `CPUID.(EAX=7,ECX=1):ECX[10]`.
    pub(super) fn enumerated() -> bool {
        use core::arch::x86_64::{__cpuid, __cpuid_count};
        // SAFETY: CPUID exists on every x86-64 processor; leaf 7 is read only if the maximum
        // basic leaf covers it, and subleaf 1 only if leaf 7 reports it. (`__cpuid` is a safe
        // function since Rust 1.87, an unsafe one before.)
        #[allow(unused_unsafe)]
        unsafe { __cpuid(0).eax >= 7 && __cpuid_count(7, 0).eax >= 1 && (__cpuid_count(7, 1).ecx >> 10) & 1 == 1 }
    }

    /// `RDDOITM eax` (F3 0F 1E F0): `DOITM_U` in bit 0. The register starts at 0, as Intel's
    /// enabling example recommends, because the NOP form leaves it unchanged.
    #[inline]
    pub(super) fn read() -> u64 {
        let mut v: u32 = 0;
        // SAFETY: a legacy NOP encoding; when enabled it writes only eax.
        unsafe { core::arch::asm!(".byte 0xf3, 0x0f, 0x1e, 0xf0", inout("eax") v, options(nomem, nostack, preserves_flags)) };
        u64::from(v & 1)
    }

    /// `SETDOITM` (F3 0F 1E FC). Not `nomem`, so it is also a compiler barrier: secret memory
    /// operations cannot be moved above it.
    #[inline]
    pub(super) fn set() {
        // SAFETY: a legacy NOP encoding; when enabled it writes only `DOITM_U`.
        unsafe { core::arch::asm!(".byte 0xf3, 0x0f, 0x1e, 0xfc", options(nostack, preserves_flags)) };
    }

    /// `WRDOITM eax` (F2 0F 1E F0): `DOITM_U` = bit 0 of the operand.
    #[inline]
    pub(super) fn write(v: u64) {
        let w = (v & 1) as u32;
        // SAFETY: a legacy NOP encoding; when enabled it writes only `DOITM_U`.
        unsafe { core::arch::asm!(".byte 0xf2, 0x0f, 0x1e, 0xf0", in("eax") w, options(nostack, preserves_flags)) };
    }

    #[inline]
    pub(super) fn is_on(v: u64) -> bool {
        v & 1 != 0
    }
}

/// Whether the data-independent timing mode is set on this thread (`None` where it is not
/// available: no FEAT_DIT, or no USER_DOITM enabled by the operating system).
pub fn dit_enabled() -> Option<bool> {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        if mode::available() {
            return Some(mode::is_on(mode::read()));
        }
        None
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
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

    /// Without USER_DOITM the guard must not execute the instructions (emulators may fault on
    /// them); with it, SETDOITM takes effect exactly when the guard reports the mode available.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn doitm_guard_matches_enumeration() {
        if !mode::enumerated() {
            assert!(!mode::available());
            assert_eq!(dit_enabled(), None);
            let _g = DitGuard::new();
            return;
        }
        let prev = mode::read();
        assert!(prev <= 1);
        mode::set();
        let on = mode::read();
        mode::write(prev);
        assert_eq!(mode::read(), prev);
        assert_eq!(on == 1, mode::available(), "SETDOITM took effect iff USER_DOITM is enabled");
    }
}
