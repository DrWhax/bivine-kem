//! BipOV-KEM & BipOV-PKE: Unstructured Post-Quantum Public-Key Encryption
//! from Bipartite Secret Subspace (Oil-and-Vinegar) and MinRank.

#![allow(clippy::needless_range_loop)]

pub mod field;
pub mod kem;
pub mod linalg;
pub mod masked;
pub mod params;
pub mod pke;
pub mod rng;
pub mod simd;
pub mod xof;
