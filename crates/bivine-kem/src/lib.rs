//! BiVine-KEM & BiVine-PKE: Unstructured Post-Quantum Public-Key Encryption
//! from Bipartite Secret Subspace (Oil-and-Vinegar) and MinRank.
//!
//! Feature matrix:
//!   - `--no-default-features`: `#![no_std]` without allocation. Exposes `field`, `params`,
//!     `simd`, `xof`, `domain`, `ct`, the shared decapsulation core `decaps_core`, the
//!     caller-scratch `baremetal` KEM and 3-share gadget API, and the HPKE building blocks
//!     (`sha256`, `hkdf`, `chacha20poly1305`, and the `hpke` key schedule and contexts).
//!   - `--no-default-features --features alloc`: `#![no_std] + alloc` with `kem`, `pke` (HPKE
//!     base mode, RFC 9180), `linalg`, and the 3-share masked decapsulation (`masked`).
//!   - Default (`std`, `alloc`, `parallel`): adds OS CSPRNG wrappers and zero-dependency
//!     `std::thread::scope` multi-core acceleration.

#![cfg_attr(not(feature = "std"), no_std)]
#![allow(clippy::needless_range_loop)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod baremetal;
pub mod chacha20poly1305;
pub mod ct;
pub mod decaps_core;
pub mod domain;
pub mod field;
pub mod hkdf;
pub mod hpke;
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
pub mod sha256;
pub mod simd;
pub mod xof;

#[cfg(feature = "alloc")]
pub use field::ZeroizingBytes;
pub use field::SharedSecret;
#[cfg(feature = "alloc")]
pub use kem::{max_threads, set_max_threads};
