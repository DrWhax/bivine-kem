# BiVine-KEM

[![CI](https://github.com/DrWhax/bivine-kem/actions/workflows/ci.yml/badge.svg)](https://github.com/DrWhax/bivine-kem/actions/workflows/ci.yml)

BiVine-KEM is an experimental post-quantum key encapsulation mechanism (KEM) over the binary field F₂₅₆ = GF(2⁸) (the AES field; version 3.0 used F₂₅₁, with the same parameter sets and sizes).
It uses a **bipartite oil-and-vinegar trapdoor** and adds no extra algebraic structure.
BiVine-PKE adds public-key encryption on top, as HPKE (RFC 9180) base mode over the KEM.
Its HPKE `kem_id` (`0xFF00 | id`) is an unregistered placeholder, so it does not interoperate with other HPKE implementations ([SPEC §6.5](SPEC.md#65-pkeencrypt_derandpk-plaintext-aad-m-and-pkedecryptsk-pke_ct-aad)).

The repository has a Rust implementation, a Lean 4 formalization, and Python cryptanalysis scripts.
It started from [Crypto Note 000067, *Oil and Vinegar Implies Public-Key Encryption*](https://github.com/anthropics/crypto-notes/tree/main/notes/000067-pke-from-oil-and-vinegar).

> [!WARNING]
> This is research code. The scheme is new, and nobody outside this project has reviewed its cryptanalysis yet.
> Do not use it to protect real data.

## How the trapdoor works

- **Secret key:** two random secret subspaces of Fⁿ, a left one `O_L` and a right one `O_R`, each of dimension `o`. It is stored as the 96-byte seed they are derived from.
- **Public key:** `K` random-looking n×n matrices `M_i`. Key generation sets one corner block of each matrix so that `O_Lᵀ · M_i · O_R = 0`.
- **Encapsulation:** pick a secret vector `r`, then send `C = Σ rᵢ·M_i + E`. `E` is a low-rank noise matrix derived from `r`.
- **Decapsulation:** compute `O_Lᵀ · C · O_R`. The public part cancels and only `O_Lᵀ · E · O_R` is left. Its kernel gives linear equations that recover `r`.
- **Two branches:** decapsulation uses the left kernel and the right kernel separately. Either branch is enough, so both must fail for decryption to fail.
- **CCA security:** a Fujisaki–Okamoto transform with implicit rejection.

Without the subspaces, recovering `r` is a MinRank-type problem.
See [paper section 3](paper/main.md#3-construction-of-bivine-kem-and-bivine-pke) for the full construction.

## Benchmarks

| Parameter set | NIST level | Public key | Ciphertext | Secret key | Shared secret |
|---|---:|---:|---:|---:|---:|
| `BiVine-KEM-128` | 1 | 266.7 KB | 23.8 KB | 97 B | 32 B |
| `BiVine-KEM-192` | 3 | 857.4 KB | 50.8 KB | 97 B | 32 B |
| `BiVine-KEM-256` | 5 | 2,052.4 KB | 91.4 KB | 97 B | 32 B |

### ARM64: Apple M5 Pro, 15-core (NEON, hardware SHA3)

| Parameter set | KeyGen | Encaps | Decaps | Decaps (masked) | Decaps (masked, 5 shares) | Decaps (bare metal) |
|---|---:|---:|---:|---:|---:|---:|
| `BiVine-KEM-128` | 1.80 ms | 0.91 ms | 1.90 ms | 35.6 ms | 95.0 ms | 6.13 ms |
| `BiVine-KEM-192` | 4.84 ms | 2.23 ms | 4.58 ms | 83.0 ms | 221.1 ms | 18.7 ms |
| `BiVine-KEM-256` | 10.20 ms | 4.78 ms | 8.90 ms | 164.1 ms | 436.7 ms | 43.8 ms |

How the numbers were measured:

- **Setup:** Rust 1.101 with `--release` and the default features. The `parallel` feature spreads keygen, encaps and decaps work across threads. Bare-metal decaps uses one core.
- **Load:** each figure is the best of four runs of `bench/compare.py --baseline` (interleaved with the last F₂₅₁ version), at a load average of about 4 to 17. Against F₂₅₁ on the same runs, GF(2⁸) is 32–34% faster in keygen, 33–37% in encaps, 51–52% in decaps, 60–63% in masked decaps and 41–42% in bare-metal decaps. The masked figures include the oblivious shuffle added after the port review, which costs 3–7% (measured against the commit before it).
- **Encaps and decaps:** these stream the public matrices from the seed. With a pre-expanded key they are faster. At level 1, encaps takes 0.21 ms and decaps 1.52 ms.
- **Masked decaps:** 3-share masking with fault checks (`decaps_masked_dfa` with a `MaskedSecretKey`). With a `MaskedSecretKey5` (5 shares, see [Side-channel and fault protection](#side-channel-and-fault-protection)) it takes about 2.7 times as long. Those figures come from a later run against the commit before the share count became generic, in which the 3-share times were 2% slower than that commit (35.0 ms at level 1).
- **Bare-metal decaps:** the `no_std`, no-allocation API (`decaps_baremetal`) on one core. It runs in constant time but is not masked.
- **Reproduce:** `cargo run --release` in `crates/bivine-kem` prints every column. `python3 bench/compare.py --runs 6` gives the best of six runs, and `--baseline REV` compares against another revision ([bench/README.md](bench/README.md)).
- **x86-64:** see below, for a desktop Intel Core i5-12400T and for a shared GitHub Actions VM.

### x86-64: Intel Core i5-12400T, 6 cores, 12 threads (AVX2, GFNI)

| Parameter set | KeyGen | Encaps | Decaps | Decaps (masked) | Decaps (masked, 5 shares) | Decaps (bare metal) |
|---|---:|---:|---:|---:|---:|---:|
| `BiVine-KEM-128` | 4.03 ms | 1.63 ms | 3.14 ms | 68.8 ms | 191.2 ms | 10.7 ms |
| `BiVine-KEM-192` | 11.36 ms | 4.70 ms | 8.21 ms | 159.9 ms | 443.2 ms | 31.8 ms |
| `BiVine-KEM-256` | 23.37 ms | 9.60 ms | 15.66 ms | 307.0 ms | 866.0 ms | 73.6 ms |

- **Setup:** commit b987529, Rust 1.101 with `--release` and the default features, on Debian 13 (Linux 6.12). Each figure is the best of six runs of `python3 bench/compare.py --runs 6`, at a load average of 0.7 to 3.2. The spread between runs was within 10%, except level 5 keygen (27%).
- **Pre-expanded key:** at level 1, encaps takes 0.28 ms and decaps 1.95 ms.
- **5 shares:** about 2.8 times the 3-share time at every level (2.7 on the M5).
- **DOITM:** this processor does not enumerate USER_DOITM (`CPUID.(7,1):ECX[10]` is 0), so the guard does nothing and these figures are without data-independent timing mode.
- **Against the M5 Pro:** 1.7 to 2.2 times slower.

### x86-64: GitHub Actions runner, Intel Xeon 6973P-C (4 vCPUs, AVX2, GFNI)

| Parameter set | KeyGen | Encaps | Decaps | Decaps (masked) | Decaps (bare metal) |
|---|---:|---:|---:|---:|---:|
| `BiVine-KEM-128` | 5.76 ms | 1.93 ms | 3.97 ms | 67.9 ms | 10.4 ms |
| `BiVine-KEM-192` | 18.41 ms | 5.50 ms | 10.48 ms | 154.2 ms | 31.7 ms |
| `BiVine-KEM-256` | 48.25 ms | 12.55 ms | 22.83 ms | 299.7 ms | 73.9 ms |

An earlier run, kept for reference: best of four runs of `bench/compare.py` on a shared 4-vCPU VM ([run 52660576252](https://github.com/DrWhax/bivine-kem/actions/runs/52660576252)), so the figures are indicative; run-to-run spread was up to 22%. The run predates the oblivious shuffle, which made masked decaps 3–7% slower on the M5. The runner type varies between runs: the last F₂₅₁ run landed on an AMD EPYC 9V45, so the two cannot be compared directly (the controlled x86 comparison is in [condition4.md](bench/f256_kernels/condition4.md)). At level 1 with a pre-expanded key, encaps takes 0.36 ms and decaps 2.26 ms. To reproduce, run the manual workflow `Benchmarks (x86-64)` ([.github/workflows/bench.yml](.github/workflows/bench.yml)), for example with `gh workflow run bench.yml`.

**Security and correctness:**

- **Estimated security:** the cheapest known attack (Double-KKM Support Minors at the Krylov limit) costs 138.4, 202.1 and 266.7 bits, from [analysis/security_estimator.py](analysis/security_estimator.py). These are the project's own estimates, and the scheme rests on new assumptions (decisional bipartite secret subspace and decisional MinRank); see [paper section 7](paper/main.md#7-limitations).
- **Design rule:** every parameter set has DFR ≤ 2^-(λ+64) and an attack margin of at least λ + 10 bits ([SPEC section 2.3](SPEC.md#23-design-rule)). The gap $o - r_E$ is 12, 16 and 20, so the DFR is below $2^{-207}$, $2^{-271}$ and $2^{-335}$ ([paper section 3.2](paper/main.md#32-correctness-and-decryption-failure-rate)).

## Quick start

```bash
cd crates/bivine-kem
cargo test --release                                 # unit and integration tests
cargo run --release --example gen_kat -- --verify    # check known-answer vectors (KEM)
cargo run --release --example gen_hpke_kat -- --verify  # check known-answer vectors (HPKE)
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
| [crates/bivine-kem/](crates/bivine-kem/) | Rust implementation of the KEM and of the PKE (HPKE with in-crate SHA-256, HKDF and ChaCha20-Poly1305). |
| [crates/bivine-inlean/](crates/bivine-inlean/) | Rust primitives checked against Lean definitions at compile time ([inlean](https://github.com/shergin/inlean)). |
| [lean/](lean/) | Lean 4 formalization (`BiVineProof`): correctness, security composition, masking gadgets. No `sorry`, no custom axioms. |
| [analysis/](analysis/) | Python security estimator, attack experiments, a reference implementation for differential testing, and the [F₂₅₆ evaluation](analysis/f256_evaluation.md) that led to the switch from F₂₅₁. |
| [scripts/](scripts/) | Assembly audits (x86-64, ARM64, Cortex-M3), a binary fault-injection audit, and a Cortex-M3 transition-leakage simulator for the masked gadgets (`leakage_sim.py`, needs `pip install unicorn==2.1.4 capstone==5.0.7 numpy`). |
| [bench/](bench/) | Benchmark harness (best-of-N and A/B against a git revision), profile parser, and the F₂₅₁ against GF(2⁸) kernel benchmark (pinned to the last F₂₅₁ commit of the library). |

### Side-channel and fault protection

| API | Protection |
|---|---|
| `decaps`, `decaps_expanded`, `decaps_baremetal` | One shared constant-time core (`decaps_core.rs`) with no secret-dependent branches or memory access, and redundant fault checks on the FO decision. `decaps_baremetal` is the `no_std` entry point without allocation. Not masked. |
| `decaps_masked_dfa` | 2nd-order masking, plus fault detection and infective countermeasures. With a `MaskedSecretKey` (3 shares) it is second order when each leakage sample depends on one value; with a `MaskedSecretKey5` (5 shares) also when a sample depends on two (register, bus and memory transitions). |

The masking and fault claims are checked by simulation and in software only. They have not been tested on real hardware.

## License

Dual-licensed under [MIT or Apache 2.0](LICENSE), at your option.
