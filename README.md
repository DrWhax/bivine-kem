# BiVine-KEM

[![CI](https://github.com/DrWhax/bivine-kem/actions/workflows/ci.yml/badge.svg)](https://github.com/DrWhax/bivine-kem/actions/workflows/ci.yml)

BiVine-KEM is an experimental post-quantum key encapsulation mechanism (KEM) over the field F₂₅₁.
It uses a **bipartite oil-and-vinegar trapdoor** and adds no extra algebraic structure.
BiVine-PKE adds public-key encryption on top (KEM + DEM).

The repository has a Rust implementation, a Lean 4 formalization, and Python cryptanalysis scripts.
It started from [Crypto Note 000067, *Oil and Vinegar Implies Public-Key Encryption*](https://github.com/anthropics/crypto-notes/tree/main/notes/000067-pke-from-oil-and-vinegar).

> [!WARNING]
> This is research code. The scheme is new, and nobody outside this project has reviewed its cryptanalysis yet.
> Do not use it to protect real data.

## How the trapdoor works

- **Secret key:** two random secret subspaces of Fⁿ, a left one `O_L` and a right one `O_R`, each of dimension `o`.
- **Public key:** `K` random-looking n×n matrices `M_i`. Key generation sets one corner block of each matrix so that `O_Lᵀ · M_i · O_R = 0`.
- **Encapsulation:** pick a secret vector `r`, then send `C = Σ rᵢ·M_i + E`. `E` is a low-rank noise matrix derived from `r`.
- **Decapsulation:** compute `O_Lᵀ · C · O_R`. The public part cancels and only `O_Lᵀ · E · O_R` is left. Its kernel gives linear equations that recover `r`.
- **Two branches:** decapsulation uses the left kernel and the right kernel separately. Either branch is enough, so both must fail for decryption to fail.
- **CCA security:** a Fujisaki–Okamoto transform with implicit rejection.

Without the subspaces, recovering `r` is a MinRank-type problem.
See [paper section 3](paper/main.md#3-construction-of-bivine-kem-and-bivine-pke) for the full construction.

## Benchmarks

| Parameter set | NIST level | Public key | Ciphertext | Shared secret |
|---|---:|---:|---:|---:|
| `BiVine-KEM-128` | 1 | 436.1 KB | 32.7 KB | 32 B |
| `BiVine-KEM-192` | 3 | 1,423.9 KB | 71.2 KB | 32 B |
| `BiVine-KEM-256` | 5 | 3,263.7 KB | 124.5 KB | 32 B |

### ARM64: Apple M5 Pro (NEON, hardware SHA3)

| Parameter set | KeyGen | Encaps | Decaps | Decaps (masked) | Decaps (bare metal) |
|---|---:|---:|---:|---:|---:|
| `BiVine-KEM-128` | 4.48 ms | 2.11 ms | 5.71 ms | 138.2 ms | 17.0 ms |
| `BiVine-KEM-192` | 10.72 ms | 5.18 ms | 13.61 ms | 347.4 ms | 52.1 ms |
| `BiVine-KEM-256` | 23.67 ms | 10.67 ms | 26.45 ms | 688.7 ms | 118.5 ms |

### x86-64: Intel Core i5-12400T (AVX2)

| Parameter set | KeyGen | Encaps | Decaps | Decaps (masked) | Decaps (bare metal) |
|---|---:|---:|---:|---:|---:|
| `BiVine-KEM-128` | 7.49 ms | 3.42 ms | 9.13 ms | 417.2 ms | 28.0 ms |
| `BiVine-KEM-192` | 28.26 ms | 10.06 ms | 25.43 ms | 1,074.5 ms | 86.2 ms |
| `BiVine-KEM-256` | 61.92 ms | 20.42 ms | 48.10 ms | 2,135.9 ms | 195.1 ms |

How the numbers were measured:

- **Setup:** Rust 1.101 with `--release` and the default features. The `parallel` feature spreads keygen, encaps and decaps work across threads (M5 Pro: 15 cores; i5-12400T: 6 cores, 12 threads). Bare-metal decaps uses one core.
- **x86-64 runs:** the machine had some background load. Each figure is the better of two runs.
- **Encaps and decaps:** these stream the public matrices from the seed. With a pre-expanded key they are faster. At level 1, encaps takes 0.59 ms on ARM64 and 1.08 ms on x86-64, and decaps takes 4.54 ms and 7.80 ms.
- **Masked decaps:** 3-share masking with fault checks (`decaps_masked_dfa`).
- **Bare-metal decaps:** the `no_std`, no-allocation API (`decaps_baremetal`) on one core. It runs in constant time but is not masked.
- **Reproduce:** `cargo run --release` in `crates/bivine-kem` prints all columns except the bare-metal one.

**Security and correctness:**

- **Estimated security:** about 132, 198 and 260 bits for the three sets, from [analysis/security_estimator.py](analysis/security_estimator.py). These are the project's own estimates.
- **Decryption failures:** the gap $o - r_E$ is 24, 32 and 40, so the DFR is below $2^{-398}$, $2^{-526}$ and $2^{-653}$. This keeps the decryption-failure term of the concrete QROM bound below $2^{-\lambda}$ at $2^{64}$ queries ([proof notes](paper/proofs/qrom_fo_and_s2d.md)).
- **Decryption failure rate:** below 2⁻¹⁴³ at level 1. See [paper section 3.2](paper/main.md#32-correctness-and-decryption-failure-rate).

## Quick start

```bash
cd crates/bivine-kem
cargo test --release                                 # unit and integration tests
cargo run --release --example gen_kat -- --verify    # check known-answer vectors
cargo run --release                                  # benchmarks

cd ../../lean && lake build                          # check the Lean proofs
```

The crate has no dependencies. It builds as `no_std` without allocation (`--no-default-features`), with `alloc`, with `std`, or with `parallel` (the default).
See [.github/workflows/ci.yml](.github/workflows/ci.yml) for every check that CI runs.

## Documentation

| Document | Contents |
|---|---|
| [SPEC.md](SPEC.md) | Byte-level specification: parameters, encodings, domain separation, algorithms, test vector. |
| [paper/main.md](paper/main.md) | Research paper: construction, security arguments, cryptanalysis, implementation, proofs, limitations. |
| [paper/proofs/qrom_fo_and_s2d.md](paper/proofs/qrom_fo_and_s2d.md) | IND-CCA2 bound in the quantum random oracle model, and a search-to-decision reduction. |
| [Limits of the approach](paper/main.md#7-limitations) | What this construction cannot do. |

## Repository layout

| Path | Contents |
|---|---|
| [crates/bivine-kem/](crates/bivine-kem/) | Rust implementation of the KEM and PKE. |
| [crates/bivine-inlean/](crates/bivine-inlean/) | Rust primitives checked against Lean definitions at compile time ([inlean](https://github.com/shergin/inlean)). |
| [lean/](lean/) | Lean 4 formalization (`BiVineProof`): correctness, security composition, masking gadgets. No `sorry`, no custom axioms. |
| [analysis/](analysis/) | Python security estimator, attack experiments, and a reference implementation for differential testing. |
| [scripts/](scripts/) | Assembly audits (x86-64, ARM64, Cortex-M3) and a binary fault-injection audit. |

### Side-channel and fault protection

| API | Protection |
|---|---|
| `decaps`, `decaps_expanded` | Constant time, no secret-dependent branches or memory access. |
| `decaps_baremetal` | Constant time, `no_std` without allocation. Has redundant fault checks on the FO decision. Not masked. |
| `decaps_masked_dfa` | 2nd-order (3-share) masking, plus fault detection and infective countermeasures. |

The masking and fault claims are checked by simulation and in software only. They have not been tested on real hardware.

## License

Dual-licensed under [MIT or Apache 2.0](LICENSE), at your option.
