//! BiVine-KEM & BiVine-PKE: Unstructured Post-Quantum Public-Key Encryption
//! from Bipartite Secret Subspace (Oil-and-Vinegar) and MinRank.
//!
//! Feature matrix:
//!   - `--no-default-features`: **pure `#![no_std]` with ZERO `alloc` (zero heap)** — exposes
//!     `field`, `params`, `simd`, `xof`, and the caller-scratchpad `baremetal` KEM & 3-share
//!     $2$-SNI gadget API for bare-metal smartcards / Cortex-M / RISC-V secure enclaves.
//!   - `--no-default-features --features alloc`: `#![no_std] + alloc` with full `kem`, `pke`,
//!     `linalg`, and 3-share $2$-SNI `masked` decapsulation.
//!   - Default (`std`, `alloc`, `parallel`): adds OS CSPRNG wrappers and zero-dependency
//!     `std::thread::scope` multi-core acceleration.

#![cfg_attr(not(feature = "std"), no_std)]
#![allow(clippy::needless_range_loop)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod baremetal;
pub mod field;
#[cfg(feature = "alloc")]
pub mod kem;
#[cfg(feature = "alloc")]
pub mod linalg;
#[cfg(feature = "alloc")]
pub mod masked;
pub mod params;
#[cfg(feature = "alloc")]
pub mod pke;
pub mod rng;
pub mod simd;
pub mod xof;

#[cfg(feature = "alloc")]
pub use field::ZeroizingBytes;
pub use field::SharedSecret;
#[cfg(feature = "alloc")]
pub use kem::{max_threads, set_max_threads};
