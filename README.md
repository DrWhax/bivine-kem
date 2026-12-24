# Unstructured Post-Quantum Public-Key Encryption from Oil-and-Vinegar

This repository resolves open problems from [Crypto Note 000067 (*Oil and Vinegar Implies Public-Key Encryption*)](https://github.com/anthropics/crypto-notes/tree/main/notes/000067-pke-from-oil-and-vinegar) without introducing algebraic structure, audits the underlying **secret subspace** assumption, constructs and implements a practical unstructured post-quantum KEM/PKE (**`BipOV-KEM` / `BipOV-PKE`**) in pure Rust, and provides a **zero-`sorry`, constructive Lean 4 proof** of the end-to-end composition.

## Repository Contents

| Path | Description |
|---|---|
| [paper/main.md](paper/main.md) | Full research paper: Secret Subspace audit, two novel attacks, Post-Quantum & tightened Note 000067 theorems, standalone `BipOV-KEM`/`BipOV-PKE` specification & security proofs, and candid assessment of Oil-and-Vinegar's fundamental limits. |
| [paper/proofs/qrom_fo_and_s2d.md](paper/proofs/qrom_fo_and_s2d.md) | Concrete QROM $\mathsf{FO}^{\not\perp}$ IND-CCA2 bound (injectivity + DFR + O2H at $q = 2^{64}$), Single-Stage Transpose-Free Bipartite Search-to-Decision Theorem, and Exact $v = 0$ Rank-1 Hybrid Transition Theorem + $\Omega(q^d)$ Codimension-$d$ Barrier. |
| [crates/bipov-kem/](crates/bipov-kem/) | Zero-dependency standalone Rust implementation of `BipOV-KEM v2` (`128/192/256`) and `BipOV-PKE` over $\mathbb{F}_{251}$: pure single-matrix ciphertext $C$ ($r$ IS the message directly, no FO mask $d$), OS CSPRNG (`src/rng.rs` via `getentropy` / Linux `getrandom(2)` / `BCryptGenRandom`), randomized APIs (`keygen`, `encaps`, `keygen_masked`, `decaps_masked_os`, `encrypt`, `decrypt_masked`), optional pre-expanded `ExpandedPublicKey` / `ExpandedSecretKey` (`encaps_expanded`, `decaps_expanded`), canonical serialization (`to_bytes`/`from_bytes` with `ZeroizingBytes`), 2-way ARMv8.2-A hardware SHA3 `Shake128x2` public expansion (168B rate), **ARM64 NEON + x86_64 AVX2** SIMD kernels, fused 2-pass oblivious CT `Decaps`, **full end-to-end 2-share ISW DPA-masked (including 2-share ISW RREF, 2-share unblinding/lifting, dummy-blended secret projection) & 4-layer DFA-hardened `MaskedSecretKey`/`decaps_masked_dfa`**, NIST-style KAT vectors (`kat/bipov_kem_kat.rsp`), volatile zeroization (`Drop` on keys & XOF sponges), unmasked + masked `dudect` Welch's *t*-test (`--dudect`), ARM64 ASM verified free of `udiv`/`sdiv`, and multi-threaded NEON high-bit attack suites (`examples/high_bit_attacks.rs`, `examples/novel_attack_avenue5.rs`). |
| [lean/](lean/) | Self-contained Lean 4 (`v4.35.0`) formalization (`BipOVProof`) proving **48 theorems across 12 modules** (`MatrixAlg`, `DualKernelRecovery`, `SecurityComposition`, `Attacks`, `EndToEndComposition`, `Field251Barrett`, `ProbDFR`, `CTGJCorrectness`, `QROMFO`, `Rank1S2D`, `MaskedDecaps`, `S2DAndCompression`) with zero `sorry` and zero custom axioms (40 constructive algebraic/arithmetic/counting/algorithm-soundness proofs + 8 abstract game-hopping accounting lemmas). |
| [analysis/security_estimator.py](analysis/security_estimator.py) | Reproducible classical & post-quantum security estimator (Support Minors $b=1\dots5$ + hybrid Grover, Kernel, Kipnis–Shamir, Intersection, Rectangular MinRank, Wedge/Schur–Macaulay, Bilinear Dual). |
| [analysis/cryptanalysis_suite.py](analysis/cryptanalysis_suite.py) | Empirical verification of 6 cryptanalytic theorems & invariants (Intersection transition at $r=3$, Schur-complement determinant attack on $\rho=1$, Bilinear Dual Attack threshold, Support-Minors $b=1$ & $b=2$ Macaulay rank parity, and dual-branch DFR). |
| [analysis/advanced_cryptanalysis.py](analysis/advanced_cryptanalysis.py) | Advanced audit suite: $b=3$ Support-Minors parity, empirical Bipartite vs. Alternating exterior/Schur–Macaulay contraction ($15 \to 225$), multi-ciphertext correlation audit, and NIST `MAXDEPTH` physical quantum gate estimates. |
| [analysis/challenge_breaker.py](analysis/challenge_breaker.py) | Real end-to-end lower-bit challenge breaker suite (Support-Minors $b=1$ message/key recovery, Combinatorial Kernel vs. $q^{r_E}$, Kipnis–Shamir $r=2$ total key break vs. $r=3$ immunity, and Bipartite bilinear linearization threshold $K \ge (v+1)^2$) + extrapolation impact analysis. |
| [analysis/novel_attacks_1_to_4.py](analysis/novel_attacks_1_to_4.py) | Novel cryptanalysis suite covering Avenues 1–4: 4 pure decision distinguishers (spectral, singularity spectrum, $\mathrm{GL}_n \times \mathrm{GL}_n$ traces, parabolic associative algebra closure), general Bipartite Schur functors + hybrid specialization + real $(1,2)$ Wedge solver, novel ciphertext-only Multi-CT Compound-Matrix key recovery, and IQS NC-rank blow-ups & hybrid shrunk-subspace bounds. |
| [analysis/nonlinear_srsp_analysis.py](analysis/nonlinear_srsp_analysis.py) | Non-linear analysis of the Simultaneous Rank-Relaxed Subspace Problem at the information-theoretic floor ($T \approx 88$ ciphertexts on L1): empirical proof of the Flat-Landscape Basin-of-Attraction Theorem ($\operatorname{rank} = \min(o, r_E+o-d)$, $2^{-36,230}$ basin density) and degree-2/degree-3 Kernel-Witness Gröbner/XL bounds. |
| [analysis/frontier_1_and_2.py](analysis/frontier_1_and_2.py) | Empirical verification of the novel 1-Row Annihilator Rank-Drop Reduction on square MinRank ($K < n$, shrinking `BipOV-Toy` $r_E=6 \to 5$) and multi-contraction kernel inclusion ($\ker \Phi_1 \subseteq \ker \Phi_s$). |
| [analysis/s2d_and_compression.py](analysis/s2d_and_compression.py) | Investigation of $r = 3$ Search-to-Decision (live polynomial-time $d^* = 2$ S2D reduction + higher-rank $q^{-s d^*}$ barrier) and unconditional unstructured PK compression lower bounds (96.1% Shannon floor + 155.5 KB global 128b PQ Pareto floor). |
| [analysis/f16_vs_f251_eval.py](analysis/f16_vs_f251_eval.py) | Pareto-optimal evaluation of bit-packed $\mathbb{F}_{16}$ vs. compact v2 $\mathbb{F}_{251}$ across NIST L1/L3/L5, proving $\mathbb{F}_{251}$ beats $\mathbb{F}_{16}$ on PK (10–13% smaller), CT (26–27% smaller), and arithmetic ops (2.2–2.3× fewer). |
| [crates/bipov-kem/challenges/manifest.txt](crates/bipov-kem/challenges/manifest.txt) | Calibrated 11-tier `BipOV-Challenge` open cryptanalytic ladder (30.6 $\to$ 260.2 bits PQ, including `BipOV-KEM-128`, `192`, and `256`) generated & verified by `examples/challenge_ladder.rs`. |
| [analysis/mosaic_tightening.py](analysis/mosaic_tightening.py) | Exact optimization of the tightened Note 000067 Mosaic Lemma constants (reducing $\lambda > 2^{10^{22}} \to 2^{2.6 \times 10^{13}}$ and PK $\lambda^{18} \to \lambda^{6.21}$). |
| [analysis/differential_test.py](analysis/differential_test.py) | Independent Python reference implementation for bit-exact differential testing against the Rust crate. |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | Automated CI pipeline running Rust `clippy -D warnings`, release tests, KAT verification (`gen_kat --verify`), challenge manifest verification, Lean 4 `lake build` (48 theorems), and Python differential/cryptanalysis checks. |

## Quickstart & Verification

```bash
# 1. Build, lint, test (including OS CSPRNG, serialization, bit-exact SIMD/SHA3x2/Python KAT & CCA tamper tests), verify KATs, benchmark, and run high-sample dudect
cd crates/bipov-kem
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo run --release --example gen_kat -- --verify
cargo run --release --example challenge_ladder -- --verify-manifest
cargo run --release
cargo run --release -- --dudect

# 2. Verify all 48 Lean 4 theorems and audit axioms (zero sorry, zero custom axioms)
cd ../../lean
lake build

# 3. Run Python cryptanalysis, lower-bit challenge breakers, security estimator, mosaic tightening, and differential KAT
cd ../analysis
python3 security_estimator.py
python3 cryptanalysis_suite.py
python3 advanced_cryptanalysis.py
python3 challenge_breaker.py
python3 mosaic_tightening.py
python3 differential_test.py
```

## Headline Results (Standalone `BipOV-KEM v2`, $\mathbb{F}_{251}$, Zero Structure, Pure Single-Matrix CT, ARM64 NEON + ARMv8.2 `Shake128x2` + Full 2-Share ISW DPA+DFA `Decaps`)

| Parameter Set | NIST Level | Conservative PQ Security | DFR | Compressed PK | Ciphertext | KeyGen | Encaps (Stream / Pre-Exp) | Oblivious CT Decaps (Stream / Pre-Exp) | Full 2-Share ISW DPA+DFA Decaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BipOV-KEM-128` | 1 | **135.1 bits** *(141.6 std)* | $< 2^{-143}$ | **181.9 KB** | **18.6 KB** | **7.50 ms** | **1.98 ms** / **0.28 ms** | **5.24 ms** / **2.18 ms** | **14.06 ms** |
| `BipOV-KEM-192` | 3 | **197.5 bits** *(204.5 std)* | $< 2^{-175}$ | **596.1 KB** | **40.6 KB** | **24.62 ms** | **6.29 ms** / **0.81 ms** | **15.12 ms** / **6.04 ms** | **36.85 ms** |
| `BipOV-KEM-256` | 5 | **260.2 bits** *(267.7 std)* | $< 2^{-223}$ | **1,423.9 KB** | **71.2 KB** | **62.69 ms** | **15.14 ms** / **1.71 ms** | **36.37 ms** / **13.07 ms** | **81.88 ms** |
