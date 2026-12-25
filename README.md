# Unstructured Post-Quantum Public-Key Encryption from Oil-and-Vinegar

This repository resolves open problems from [Crypto Note 000067 (*Oil and Vinegar Implies Public-Key Encryption*)](https://github.com/anthropics/crypto-notes/tree/main/notes/000067-pke-from-oil-and-vinegar) without introducing algebraic structure, audits the underlying **secret subspace** assumption, constructs and implements a practical unstructured post-quantum KEM/PKE (**`BipOV-KEM` / `BipOV-PKE`**) in pure Rust, and provides a **zero-`sorry`, constructive Lean 4 proof** of the end-to-end composition.

## Repository Contents

| Path | Description |
|---|---|
| [SPEC.md](SPEC.md) | Byte-level FIPS-203-style wire specification for `BipOV-KEM v2` & `BipOV-PKE v2` (field encoding, parameter table, domain separation registry, exact XOF sampling, wire layouts, pseudocode, and normative KAT vectors). |
| [paper/main.md](paper/main.md) | Full research paper: Secret Subspace audit, two novel attacks, Post-Quantum & tightened Note 000067 theorems, standalone `BipOV-KEM`/`BipOV-PKE` specification & security proofs, and candid assessment of Oil-and-Vinegar's fundamental limits. |
| [paper/proofs/qrom_fo_and_s2d.md](paper/proofs/qrom_fo_and_s2d.md) | Concrete QROM $\mathsf{FO}^{\not\perp}$ IND-CCA2 bound (injectivity + DFR + O2H at $q = 2^{64}$), Single-Stage Transpose-Free Bipartite Search-to-Decision Theorem, and Exact $v = 0$ Rank-1 Hybrid Transition Theorem + $\Omega(q^d)$ Codimension-$d$ Barrier. |
| [crates/bipov-kem/](crates/bipov-kem/) | Zero-dependency `#![no_std] + alloc` standalone Rust implementation (zero C FFI) of `BipOV-KEM v2` (`128/192/256`) and `BipOV-PKE` over $\mathbb{F}_{251}$: pure single-matrix ciphertext $C$ ($r$ IS the message directly, no FO mask $d$), OS CSPRNG (`src/rng.rs`), `#[must_use]` / non-`Clone` `SecretKey` & zeroizing constant-time `SharedSecret`, optional `parallel` feature + runtime `set_max_threads()` cap for zero-dependency `std::thread::scope` multi-core `KeyGen` / streaming `Encaps` / `Decaps` / `MaskedDecaps` / `ExpandedPublicKey::from_pk`, optional pre-expanded `ExpandedPublicKey` / `ExpandedSecretKey` / `ExpandedMaskedSecretKey`, canonical serialization with full-$K$ trapdoor & Share-MAC verification, **4-way AVX2 Keccak `Shake128x4` on `x86_64` + 2-way ARMv8.2-A hardware SHA3 `Shake128x2` on `aarch64`**, **ARM64 NEON + x86_64 AVX2** SIMD kernels, fused 2-pass oblivious CT `Decaps`, **full end-to-end 2-share ISW DPA-masked (with compiler share-separation barriers, 2-share ISW RREF, 2-share unblinding/lifting, dummy-blended secret projection) & 4-layer DFA-hardened `MaskedSecretKey`/`decaps_masked_dfa`**, NIST-style KAT vectors (`kat/bipov_kem_kat.rsp`), 10,000+ case adversarial fuzz/stress suite (`tests/fuzz_stress.rs`), volatile zeroization (`Drop` on keys, `SharedSecret`, & XOF sponges), unmasked + masked `dudect` Welch's *t*-test (`--dudect`), **automated ARM64 (`0 udiv/sdiv`) & `x86_64` AVX2 (`0 div/idiv`, 1,505 AVX2 ops) assembly audit (`scripts/audit_asm.py`)**, and multi-threaded NEON + CSR Sparse Wiedemann `b=1`/`b=2` attack/calibration suites (`examples/wiedemann_calibration.rs`). |
| [crates/bipov-inlean/](crates/bipov-inlean/) | Companion **`inlean 0.2.3`** Rust $\leftrightarrow$ Lean 4 (`v4.36.0`) compile-time verified crate proving **17 `bipov-kem` primitives** (`fp_add`, `fp_sub`, `barrett_u16`, `barrett_u32`, `barrett_u64_fold`, `fp_mul`, `fp_inv`, `ct_select`, `ct_nonzero_mask`, `isw_refresh`, `isw_mul`, `isw_rref_row_update`, `fo_ct_select_byte`, `ct_row_elim_step`, `onehot_pivot_update`, `isw_dummy_blend`, `params_validate`) directly inside `inlean::lean!` with vendored `.inlean/` offline builds (`INLEAN_OFFLINE=1`) and exhaustive differential equivalence tests against `bipov-kem`. |
| [lean/](lean/) | Self-contained Lean 4 (`v4.35.0`) formalization (`BipOVProof`) proving **72 theorems across 15 modules** (`MatrixAlg`, `DualKernelRecovery`, `SecurityComposition`, `Attacks`, `EndToEndComposition`, `Field251Barrett`, `ProbDFR`, `CTGJCorrectness`, `QROMFO`, `Rank1S2D`, `MaskedDecaps`, `S2DAndCompression`, `MaskedProbingSecurity`, `ConcreteGameHopping`, `QuantumO2H`) with zero `sorry` and zero custom axioms — including **arbitrary-depth inductive 1-SNI circuit composition + Step-6B dummy-blending 1-SNI** (`MaskedProbingSecurity`), concrete finite-`PMF` game-hopping (`ConcreteGameHopping`), and **sharp factor-2 Ambainis–Hamburg–Unruh QROM O2H wired into BOTH the DFR and challenge-reprogramming hops of `QROMFO`** (`QuantumO2H` $\to$ `QROMFO`). |
| [analysis/security_estimator.py](analysis/security_estimator.py) | Reproducible classical & post-quantum security estimator (Support Minors $b=1\dots5$ + hybrid Grover, Kernel, Kipnis–Shamir, Intersection, Rectangular MinRank, Wedge/Schur–Macaulay, Bilinear Dual). |
| [analysis/cryptanalysis_suite.py](analysis/cryptanalysis_suite.py) | Empirical verification of 6 cryptanalytic theorems & invariants (Intersection transition at $r=3$, Schur-complement determinant attack on $\rho=1$, Bilinear Dual Attack threshold, Support-Minors $b=1$ & $b=2$ Macaulay rank parity, and dual-branch DFR). |
| [analysis/advanced_cryptanalysis.py](analysis/advanced_cryptanalysis.py) | Advanced audit suite: $b=3$ Support-Minors parity, empirical Bipartite vs. Alternating exterior/Schur–Macaulay contraction ($15 \to 225$), multi-ciphertext correlation audit, and NIST `MAXDEPTH` physical quantum gate estimates. |
| [analysis/challenge_breaker.py](analysis/challenge_breaker.py) | Real end-to-end lower-bit challenge breaker suite (Support-Minors $b=1$ message/key recovery, Combinatorial Kernel vs. $q^{r_E}$, Kipnis–Shamir $r=2$ total key break vs. $r=3$ immunity, and Bipartite bilinear linearization threshold $K \ge (v+1)^2$) + extrapolation impact analysis. |
| [analysis/novel_attacks_1_to_4.py](analysis/novel_attacks_1_to_4.py) | Novel cryptanalysis suite covering Avenues 1–4: 4 pure decision distinguishers (spectral, singularity spectrum, $\mathrm{GL}_n \times \mathrm{GL}_n$ traces, parabolic associative algebra closure), general Bipartite Schur functors + hybrid specialization + real $(1,2)$ Wedge solver, novel ciphertext-only Multi-CT Compound-Matrix key recovery, and IQS NC-rank blow-ups & hybrid shrunk-subspace bounds. |
| [analysis/nonlinear_srsp_analysis.py](analysis/nonlinear_srsp_analysis.py) | Non-linear analysis of the Simultaneous Rank-Relaxed Subspace Problem at the information-theoretic floor ($T \approx 88$ ciphertexts on L1): empirical proof of the Flat-Landscape Basin-of-Attraction Theorem ($\operatorname{rank} = \min(o, r_E+o-d)$, $2^{-36,230}$ basin density) and degree-2/degree-3 Kernel-Witness Gröbner/XL bounds. |
| [analysis/frontier_1_and_2.py](analysis/frontier_1_and_2.py) | Empirical verification of the novel 1-Row Annihilator Rank-Drop Reduction on square MinRank ($K < n$, shrinking `BipOV-Toy` $r_E=6 \to 5$) and multi-contraction kernel inclusion ($\ker \Phi_1 \subseteq \ker \Phi_s$). |
| [analysis/s2d_and_compression.py](analysis/s2d_and_compression.py) | Investigation of $r = 3$ Search-to-Decision (live polynomial-time $d^* = 2$ S2D reduction + higher-rank $q^{-s d^*}$ barrier) and unconditional unstructured PK compression lower bounds (96.1% Shannon floor + 155.5 KB global 128b PQ Pareto floor). |
| [analysis/f16_vs_f251_eval.py](analysis/f16_vs_f251_eval.py) | Pareto-optimal evaluation of bit-packed $\mathbb{F}_{16}$ vs. compact v2 $\mathbb{F}_{251}$ across NIST L1/L3/L5, proving $\mathbb{F}_{251}$ beats $\mathbb{F}_{16}$ on PK (10–13% smaller), CT (26–27% smaller), and arithmetic ops (2.2–2.3× fewer). |
| [analysis/joint_subspace_minrank_audit.py](analysis/joint_subspace_minrank_audit.py) | Joint Subspace+MinRank cryptanalysis (single-CT, cross-CT `C1-C2`, 3-tensor flattenings `[M_i, C_t]`, 1-row annihilator) and full-rank `Dec-BipSS` associative-algebra & hybrid-chain invariant audit at $r = 2$ vs. $r = 3$. |
| [analysis/fullrank_s2d_r3.py](analysis/fullrank_s2d_r3.py) | Full-rank $r = 3$ `Dec-BipSS` Search-to-Decision investigation (ambient lifting triviality, dual left-annihilator polynomial-time membership oracle without a decision oracle, exact `q^-o` rank-1 hybrid collapse to $\mathcal{H}_{o,o-1}$, and sharp-threshold black-box barriers across L1/L3/L5). |
| [analysis/support_minors_b2_solver.py](analysis/support_minors_b2_solver.py) | Real Support-Minors $b = 2$ sparse Macaulay + Sparse Wiedemann (Berlekamp–Massey over $\mathbb{F}_{251}$) solver at exact BipOV aspect ratio ($r=3, r_E/o=0.80$ where $b=1$ fails), confirming exact rank parity vs. Uniform MinRank and $+2.95$ to $+3.10$ bits conservative safety margin. |
| [crates/bipov-kem/challenges/manifest.txt](crates/bipov-kem/challenges/manifest.txt) | Calibrated 11-tier `BipOV-Challenge` open cryptanalytic ladder (30.6 $\to$ 260.2 bits PQ, including `BipOV-KEM-128`, `192`, and `256`) generated & verified by `examples/challenge_ladder.rs` and hardware-calibrated by `examples/wiedemann_calibration.rs`. |
| [analysis/mosaic_tightening.py](analysis/mosaic_tightening.py) | Exact optimization of the tightened Note 000067 Mosaic Lemma constants (reducing $\lambda > 2^{10^{22}} \to 2^{2.6 \times 10^{13}}$ and PK $\lambda^{18} \to \lambda^{6.21}$). |
| [analysis/differential_test.py](analysis/differential_test.py) | Independent Python reference implementation for bit-exact differential testing against the Rust crate. |
| [scripts/audit_asm.py](scripts/audit_asm.py) | Automated division-free (`0 div/idiv/udiv/sdiv`) & SIMD (NEON/AVX2) assembly audit gate run in CI. |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | Automated CI pipeline running Rust feature-matrix clippy (`parallel` + `std`-only + `no_std` + `wasm32`), release tests, automated ASM audit (`scripts/audit_asm.py`), KAT verification (`gen_kat --verify`), challenge manifest verification, offline `bipov-inlean` verification (17 primitives), Lean 4 `lake build` (72 theorems), and Python differential/cryptanalysis checks. |

## Quickstart & Verification

```bash
# 1. Build, lint, test (including OS CSPRNG, serialization, bit-exact SIMD/SHA3x2/Python KAT & CCA tamper tests), verify KATs, audit ASM, benchmark, and run high-sample dudect
cd crates/bipov-kem
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo run --release --example gen_kat -- --verify
cargo run --release --example challenge_ladder -- --verify-manifest
cargo run --release --example wiedemann_calibration
cargo run --release
cargo run --release -- --dudect
python3 ../../scripts/audit_asm.py

# 1b. Verify 17 compile-time Lean-verified Rust primitives against bipov-kem (zero Lean needed with vendored .inlean/)
cd ../bipov-inlean
INLEAN_OFFLINE=1 cargo test --release

# 2. Verify all 72 Lean 4 theorems and audit axioms (zero sorry, zero custom axioms)
cd ../../lean
lake build

# 3. Run Python cryptanalysis, b=2 Support-Minors Wiedemann calibration, full-rank r=3 S2D audit, security estimator, mosaic tightening, and differential KAT
cd ../analysis
python3 security_estimator.py
python3 cryptanalysis_suite.py
python3 advanced_cryptanalysis.py
python3 challenge_breaker.py
python3 fullrank_s2d_r3.py
python3 support_minors_b2_solver.py
python3 mosaic_tightening.py
python3 differential_test.py
```

## Headline Results (Standalone `BipOV-KEM v2`, $\mathbb{F}_{251}$, Zero Structure, Pure Single-Matrix CT, ARM64 NEON + ARMv8.2 `Shake128x2` + Zero-Dep Multi-Core Streaming + Full 2-Share ISW DPA+DFA `Decaps`)

| Parameter Set | NIST Level | Conservative PQ Security | DFR | Compressed PK | Ciphertext | KeyGen (Multi-Core) | Encaps (Stream / Pre-Exp) | Oblivious CT Decaps (Stream / Pre-Exp) | Full 2-Share ISW DPA+DFA Decaps (Stream / Pre-Exp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BipOV-KEM-128` | 1 | **135.1 bits** *(141.6 std)* | $< 2^{-143}$ | **181.9 KB** | **18.6 KB** | **2.14 ms** | **1.02 ms** / **0.29 ms** | **2.69 ms** / **2.15 ms** | **10.96 ms** / **10.66 ms** |
| `BipOV-KEM-192` | 3 | **197.5 bits** *(204.5 std)* | $< 2^{-175}$ | **596.1 KB** | **40.6 KB** | **5.69 ms** | **2.54 ms** / **0.78 ms** | **6.92 ms** / **6.01 ms** | **27.10 ms** / **27.30 ms** |
| `BipOV-KEM-256` | 5 | **260.2 bits** *(267.7 std)* | $< 2^{-223}$ | **1,423.9 KB** | **71.2 KB** | **10.66 ms** | **5.04 ms** / **1.71 ms** | **13.33 ms** / **12.95 ms** | **56.83 ms** / **57.97 ms** |
