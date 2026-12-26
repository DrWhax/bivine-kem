# BiVine-KEM (`bivine-kem`) — Unstructured Post-Quantum PKE/KEM from Bipartite Oil-and-Vinegar

This repository resolves open problems from [Crypto Note 000067 (*Oil and Vinegar Implies Public-Key Encryption*)](https://github.com/anthropics/crypto-notes/tree/main/notes/000067-pke-from-oil-and-vinegar) without introducing algebraic structure, audits the underlying **secret subspace** assumption, constructs and implements a practical unstructured post-quantum KEM/PKE (**`BiVine-KEM` / `BiVine-PKE`**) in pure Rust, and provides a **zero-`sorry`, constructive Lean 4 proof** of the end-to-end composition.

## Repository Contents

| Path | Description |
|---|---|
| [SPEC.md](SPEC.md) | Byte-level FIPS-203-style wire specification for `BiVine-KEM v2` & `BiVine-PKE v2` (field encoding, parameter table, domain separation registry, exact XOF sampling, wire layouts, pseudocode, and normative KAT vectors). |
| [paper/main.md](paper/main.md) | Full research paper: Secret Subspace audit, two novel attacks, Post-Quantum & tightened Note 000067 theorems, standalone `BiVine-KEM`/`BiVine-PKE` specification & security proofs, and candid assessment of Oil-and-Vinegar's fundamental limits. |
| [paper/proofs/qrom_fo_and_s2d.md](paper/proofs/qrom_fo_and_s2d.md) | Concrete QROM $\mathsf{FO}^{\not\perp}$ IND-CCA2 bound (injectivity + DFR + O2H at $q = 2^{64}$), Single-Stage Transpose-Free Bipartite Search-to-Decision Theorem, and Exact $v = 0$ Rank-1 Hybrid Transition Theorem + $\Omega(q^d)$ Codimension-$d$ Barrier. |
| [crates/bivine-kem/](crates/bivine-kem/) | Zero-dependency standalone Rust implementation (zero C FFI) of `BiVine-KEM v2` (`128/192/256`, hardened `r_E = 38/59/79`) and `BiVine-PKE` over $\mathbb{F}_{251}$: pure **`#![no_std]` zero-`alloc` bare-metal scratchpad API** (`src/baremetal.rs`, `--no-default-features`; constant-time but **not DPA-masked**, with a redundant fault-checked FO decision and a `ValidatedSecretKey` binding — use `decaps_masked_dfa` where masking is required) plus `#![no_std] + alloc` / `std` / `parallel`, pure single-matrix ciphertext $C$, OS CSPRNG, `#[must_use]` / non-`Clone` `SecretKey`, pre-expanded key caches, 4-way AVX2 `Shake128x4` / 2-way ARMv8.2 SHA3 `Shake128x2`, ARM64 NEON + x86_64 AVX2 SIMD, **EAL5/6-ready (`AVA_VAN.5` software layer) 2nd-order (3-share, $2$-SNI) DPA-masked, division-free Fisher–Yates loop-shuffled, triple-encoded De Morgan FO & 3-share infective-CFI `decaps_masked_dfa`**, single/double/stage-skip FI suite, 1st+2nd-order bivariate HW TVLA, real ARM64 binary `NOP` FI audit ([scripts/binary_fi_audit.py](scripts/binary_fi_audit.py)), KATs, fuzz/stress tests, `dudect`, and `0`-division ASM audit. |
| [crates/bivine-inlean/](crates/bivine-inlean/) | Companion **`inlean 0.2.3`** Rust $\leftrightarrow$ Lean 4 (`v4.36.0`) compile-time verified crate proving **21 `bivine-kem` primitives** (including 3-share $2$-SNI `isw_refresh3`, `isw_mul3`, `sec_and3_u64`, `a2b_3share_add5`) directly inside `inlean::lean!` with vendored `.inlean/` offline builds (`INLEAN_OFFLINE=1`). |
| [lean/](lean/) | Self-contained Lean 4 (`v4.35.0`) formalization (`BiVineProof`) proving **85 theorems across 15 modules** with zero `sorry` and zero custom axioms — including 1st- and 2nd-order ($2$-SNI, 3-share) ISW/Boolean/A2B/B2A probing security & triple-encoded infective-CFI fault soundness (`MaskedProbingSecurity`), concrete finite-`PMF` game-hopping (`ConcreteGameHopping`), and first-principles sharp factor-2 QROM O2H wired into `QROMFO` (`QuantumO2H` $\to$ `QROMFO`). |
| [analysis/security_estimator.py](analysis/security_estimator.py) | Reproducible classical & post-quantum security estimator (Support Minors $b=1\dots5$ + hybrid Grover, Kernel, Kipnis–Shamir, Intersection, Rectangular MinRank, Wedge/Schur–Macaulay, Bilinear Dual). |
| [analysis/cryptanalysis_suite.py](analysis/cryptanalysis_suite.py) | Empirical verification of 6 cryptanalytic theorems & invariants (Intersection transition at $r=3$, Schur-complement determinant attack on $\rho=1$, Bilinear Dual Attack threshold, Support-Minors $b=1$ & $b=2$ Macaulay rank parity, and dual-branch DFR). |
| [analysis/advanced_cryptanalysis.py](analysis/advanced_cryptanalysis.py) | Advanced audit suite: $b=3$ Support-Minors parity, empirical Bipartite vs. Alternating exterior/Schur–Macaulay contraction ($15 \to 225$), multi-ciphertext correlation audit, and NIST `MAXDEPTH` physical quantum gate estimates. |
| [analysis/challenge_breaker.py](analysis/challenge_breaker.py) | Real end-to-end lower-bit challenge breaker suite (Support-Minors $b=1$ message/key recovery, Combinatorial Kernel vs. $q^{r_E}$, Kipnis–Shamir $r=2$ total key break vs. $r=3$ immunity, and Bipartite bilinear linearization threshold $K \ge (v+1)^2$) + extrapolation impact analysis. |
| [analysis/novel_attacks_1_to_4.py](analysis/novel_attacks_1_to_4.py) | Novel cryptanalysis suite covering Avenues 1–4: 4 pure decision distinguishers (spectral, singularity spectrum, $\mathrm{GL}_n \times \mathrm{GL}_n$ traces, parabolic associative algebra closure), general Bipartite Schur functors + hybrid specialization + real $(1,2)$ Wedge solver, novel ciphertext-only Multi-CT Compound-Matrix key recovery, and IQS NC-rank blow-ups & hybrid shrunk-subspace bounds. |
| [analysis/nonlinear_srsp_analysis.py](analysis/nonlinear_srsp_analysis.py) | Non-linear analysis of the Simultaneous Rank-Relaxed Subspace Problem at the information-theoretic floor ($T \approx 88$ ciphertexts on L1): empirical proof of the Flat-Landscape Basin-of-Attraction Theorem ($\operatorname{rank} = \min(o, r_E+o-d)$, $2^{-36,230}$ basin density) and degree-2/degree-3 Kernel-Witness Gröbner/XL bounds. |
| [analysis/frontier_1_and_2.py](analysis/frontier_1_and_2.py) | Empirical verification of the novel 1-Row Annihilator Rank-Drop Reduction on square MinRank ($K < n$, shrinking `BiVine-Toy` $r_E=6 \to 5$) and multi-contraction kernel inclusion ($\ker \Phi_1 \subseteq \ker \Phi_s$). |
| [analysis/s2d_and_compression.py](analysis/s2d_and_compression.py) | Investigation of $r = 3$ Search-to-Decision (live polynomial-time $d^* = 2$ S2D reduction + higher-rank $q^{-s d^*}$ barrier) and unconditional unstructured PK compression lower bounds (96.1% Shannon floor + 155.5 KB global 128b PQ Pareto floor). |
| [analysis/f16_vs_f251_eval.py](analysis/f16_vs_f251_eval.py) | Pareto-optimal evaluation of bit-packed $\mathbb{F}_{16}$ vs. compact v2 $\mathbb{F}_{251}$ across NIST L1/L3/L5, proving $\mathbb{F}_{251}$ beats $\mathbb{F}_{16}$ on PK (10–13% smaller), CT (26–27% smaller), and arithmetic ops (2.2–2.3× fewer). |
| [analysis/joint_subspace_minrank_audit.py](analysis/joint_subspace_minrank_audit.py) | Joint Subspace+MinRank cryptanalysis (single-CT, cross-CT `C1-C2`, 3-tensor flattenings `[M_i, C_t]`, 1-row annihilator) and full-rank `Dec-BipSS` associative-algebra & hybrid-chain invariant audit at $r = 2$ vs. $r = 3$. |
| [analysis/fullrank_s2d_r3.py](analysis/fullrank_s2d_r3.py) | Full-rank $r = 3$ `Dec-BipSS` Search-to-Decision investigation (ambient lifting triviality, dual left-annihilator polynomial-time membership oracle without a decision oracle, exact `q^-o` rank-1 hybrid collapse to $\mathcal{H}_{o,o-1}$, and sharp-threshold black-box barriers across L1/L3/L5). |
| [analysis/support_minors_b2_solver.py](analysis/support_minors_b2_solver.py) | Real Support-Minors $b = 2$ sparse Macaulay + Sparse Wiedemann (Berlekamp–Massey over $\mathbb{F}_{251}$) solver at exact BiVine aspect ratio ($r=3, r_E/o=0.80$ where $b=1$ fails), confirming exact rank parity vs. Uniform MinRank and $+2.95$ to $+3.10$ bits conservative safety margin. |
| [crates/bivine-kem/challenges/manifest.txt](crates/bivine-kem/challenges/manifest.txt) | Calibrated 11-tier `BiVine-Challenge` open cryptanalytic ladder (30.6 $\to$ 260.2 bits PQ, including `BiVine-KEM-128`, `192`, and `256`) generated & verified by `examples/challenge_ladder.rs` and hardware-calibrated by `examples/wiedemann_calibration.rs`. |
| [analysis/mosaic_tightening.py](analysis/mosaic_tightening.py) | Exact optimization of the tightened Note 000067 Mosaic Lemma constants (reducing $\lambda > 2^{10^{22}} \to 2^{2.6 \times 10^{13}}$ and PK $\lambda^{18} \to \lambda^{6.21}$). |
| [analysis/differential_test.py](analysis/differential_test.py) | Independent Python reference implementation for bit-exact differential testing against the Rust crate. |
| [scripts/audit_asm.py](scripts/audit_asm.py) | Automated division-free (`0 div/idiv/udiv/sdiv`) & SIMD (NEON/AVX2) assembly audit gate run in CI. |
| [analysis/revlex_sm_optimizer.py](analysis/revlex_sm_optimizer.py) & `analysis/redteam_attacks_*.py` | 50-attack red-team campaign (Waves 1–6): Double-KKM Support-Minors, Block-Lanczos & asymmetric Block-Wiedemann, Koszul/Derksen–Makam/Burnside/Jordan/cross-ratio/biclique `Dec-BipSS` invariants ($r=2$ broken, $r=3$ parity), lattice audit, and CHES Attack-41 DPA discovery + patched 1,000-trace TVLA (`|t|=1.82`). |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | Automated CI: Rust feature-matrix clippy (`parallel`, `std`, `alloc`, pure zero-`alloc` `no_std`, `wasm32`), release tests, ASM audit, KAT & challenge checks, offline `bivine-inlean` (21 primitives), Lean 4 `lake build` (85 theorems), and Python differential/cryptanalysis checks. |

## Quickstart & Verification

```bash
# 1. Build, lint, test (including OS CSPRNG, serialization, bit-exact SIMD/SHA3x2/Python KAT & CCA tamper tests), verify KATs, audit ASM, benchmark, and run high-sample dudect
cd crates/bivine-kem
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo run --release --example gen_kat -- --verify
cargo run --release --example challenge_ladder -- --verify-manifest
cargo run --release --example wiedemann_calibration
cargo run --release
cargo run --release -- --dudect
python3 ../../scripts/audit_asm.py

# 1b. Verify 21 compile-time Lean-verified Rust primitives against bivine-kem (zero Lean needed with vendored .inlean/)
cd ../bivine-inlean
INLEAN_OFFLINE=1 cargo test --release

# 2. Verify all 85 Lean 4 theorems and audit axioms (zero sorry, zero custom axioms)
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

## Headline Results (Standalone `BiVine-KEM v2`, $\mathbb{F}_{251}$, Zero Structure, Hardened $r_E = 38/59/79$, Double-KKM + Stacked-$\mathbf{W}_{\bar{S}}$ Bounds)

| Parameter Set | NIST Level | ADWXXZ-25 `1M` BW / Double-KKM `cons` | DFR | Compressed PK | Ciphertext | KeyGen (Multi-Core) | Encaps (Stream / Pre-Exp) | Oblivious CT Decaps (Stream / Pre-Exp) | 3-Share $2$-SNI + CFI Decaps (Stream / Pre-Exp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BiVine-KEM-128` | 1 | **132.1** / **132.5 bits** *(139.0 std)* | $< 2^{-143.5}$ | **181.9 KB** | **18.6 KB** | **2.93 ms** | **1.39 ms** / **0.36 ms** | **3.57 ms** / **2.62 ms** | **90.57 ms** / **90.03 ms** |
| `BiVine-KEM-192` | 3 | **195.9** / **196.2 bits** *(203.3 std)* | $< 2^{-159.4}$ | **596.1 KB** | **40.6 KB** | **6.08 ms** | **2.92 ms** / **0.98 ms** | **7.89 ms** / **7.39 ms** | **216.84 ms** / **218.84 ms** |
| `BiVine-KEM-256` | 5 | **259.4** / **259.7 bits** *(267.2 std)* | $< 2^{-191.3}$ | **1,423.9 KB** | **71.2 KB** | **11.53 ms** | **5.77 ms** / **2.09 ms** | **16.56 ms** / **16.24 ms** | **431.40 ms** / **433.94 ms** |
