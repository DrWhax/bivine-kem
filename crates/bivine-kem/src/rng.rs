//! Zero-dependency OS Cryptographic Pseudo-Random Number Generator (CSPRNG).
//!
//! Uses:
//! - macOS / iOS / BSD: `getentropy(2)` (direct Darwin/libc CSPRNG syscall),
//! - Linux: `getrandom(2)` (kernel CSPRNG syscall, zero file descriptors required),
//! - Other Unix: `/dev/urandom` (kernel CSPRNG),
//! - Windows: `BCryptGenRandom` (`BCRYPT_USE_SYSTEM_PREFERRED_RNG`),
//! - WASI preview 1 (`wasm32-wasip1`): the host's `random_get`.
//!
//! Other targets (for example `wasm32-unknown-unknown`) have no entropy source here and return
//! [`RngError`]; use the `*_deterministic` APIs with caller-supplied seeds there.

use core::fmt;

/// Error returned when the operating system CSPRNG fails to supply entropy.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RngError;

impl fmt::Display for RngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "OS CSPRNG failed to supply cryptographic entropy")
    }
}

impl core::error::Error for RngError {}

/// Fill `out` with cryptographically secure random bytes from the OS CSPRNG.
#[cfg(feature = "std")]
pub fn os_random_bytes(out: &mut [u8]) -> Result<(), RngError> {
    if out.is_empty() {
        return Ok(());
    }

    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd", target_os = "openbsd"))]
    {
        unsafe extern "C" {
            fn getentropy(buf: *mut u8, buflen: usize) -> i32;
        }
        for chunk in out.chunks_mut(256) {
            // SAFETY: `chunk` is a valid mutable slice of length <= 256 (POSIX getentropy limit).
            let rc = unsafe { getentropy(chunk.as_mut_ptr(), chunk.len()) };
            if rc != 0 {
                return Err(RngError);
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn getrandom(buf: *mut core::ffi::c_void, buflen: usize, flags: u32) -> isize;
        }
        let mut offset = 0usize;
        while offset < out.len() {
            // SAFETY: valid writable slice pointer and remaining length; flags = 0 uses kernel urandom pool.
            let n = unsafe {
                getrandom(
                    out.as_mut_ptr().add(offset) as *mut core::ffi::c_void,
                    out.len() - offset,
                    0,
                )
            };
            if n > 0 {
                offset += n as usize;
            } else {
                // Retry on EINTR; fail closed on any other OS error
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(RngError);
            }
        }
        Ok(())
    }

    #[cfg(all(
        unix,
        not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "linux"
        ))
    ))]
    {
        use std::fs::File;
        use std::io::Read;
        let mut f = File::open("/dev/urandom").map_err(|_| RngError)?;
        f.read_exact(out).map_err(|_| RngError)?;
        Ok(())
    }

    #[cfg(windows)]
    {
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        #[link(name = "bcrypt")]
        unsafe extern "system" {
            fn BCryptGenRandom(
                h_algorithm: *mut core::ffi::c_void,
                pb_buffer: *mut u8,
                cb_buffer: u32,
                dw_flags: u32,
            ) -> i32;
        }
        for chunk in out.chunks_mut(u32::MAX as usize) {
            // SAFETY: valid buffer pointer and length for BCryptGenRandom.
            let status = unsafe {
                BCryptGenRandom(
                    core::ptr::null_mut(),
                    chunk.as_mut_ptr(),
                    chunk.len() as u32,
                    BCRYPT_USE_SYSTEM_PREFERRED_RNG,
                )
            };
            if status < 0 {
                return Err(RngError);
            }
        }
        Ok(())
    }

    #[cfg(all(target_os = "wasi", target_env = "p1"))]
    {
        // Raw import, as in the `wasi` crate: `random_get(buf: i32, buf_len: i32) -> errno`.
        #[link(wasm_import_module = "wasi_snapshot_preview1")]
        unsafe extern "C" {
            fn random_get(buf: *mut u8, buf_len: usize) -> i32;
        }
        // SAFETY: valid buffer pointer and length; the host writes exactly `out.len()` bytes.
        let errno = unsafe { random_get(out.as_mut_ptr(), out.len()) };
        if errno != 0 {
            return Err(RngError);
        }
        Ok(())
    }

    #[cfg(not(any(unix, windows, all(target_os = "wasi", target_env = "p1"))))]
    {
        let _ = out;
        Err(RngError)
    }
}

/// Draw 32 cryptographically secure random bytes from the OS CSPRNG.
#[cfg(feature = "std")]
pub fn os_random_32() -> Result<[u8; 32], RngError> {
    let mut buf = [0u8; 32];
    os_random_bytes(&mut buf)?;
    Ok(buf)
}

/// Draw 96 cryptographically secure random bytes (768 bits) from the OS CSPRNG
/// for KeyGen master seeds (`pk_seed_in || sk_seed`) and encapsulation seeds `m`.
#[cfg(feature = "std")]
pub fn os_random_96() -> Result<[u8; 96], RngError> {
    let mut buf = [0u8; 96];
    os_random_bytes(&mut buf)?;
    Ok(buf)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn test_os_csprng_non_degenerate_and_distinct() {
        let a = os_random_32().expect("OS CSPRNG must succeed");
        let b = os_random_32().expect("OS CSPRNG must succeed");
        assert_ne!(a, [0u8; 32]);
        assert_ne!(b, [0u8; 32]);
        assert_ne!(a, b);
    }
}
