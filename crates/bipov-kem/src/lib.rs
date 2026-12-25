//! BipOV-KEM & BipOV-PKE: Unstructured Post-Quantum Public-Key Encryption
//! from Bipartite Secret Subspace (Oil-and-Vinegar) and MinRank.
//!
//! Supports `#![no_std]` + `alloc` when built with `--no-default-features`
//! (all deterministic KEM/PKE, masked DPA/DFA decapsulation, and serialization APIs
//! remain available; OS CSPRNG convenience wrappers require the default `std` feature).

#![cfg_attr(not(feature = "std"), no_std)]
#![allow(clippy::needless_range_loop)]

extern crate alloc;

pub mod field;
pub mod kem;
pub mod linalg;
pub mod masked;
pub mod params;
pub mod pke;
pub mod rng;
pub mod simd;
pub mod xof;

pub use field::{SharedSecret, ZeroizingBytes};
pub use kem::{max_threads, set_max_threads};
