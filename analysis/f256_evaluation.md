# F₂₅₆ instead of F₂₅₁ for BiVine-KEM: evaluation

**Question.** Should BiVine-KEM move from the prime field F₂₅₁ to the binary field F₂₅₆ = GF(2⁸)? The claim to check: the paper's reason for odd q does not apply to bipartite forms. If so, F₂₅₆ gives the same security at the same size, and it removes rejection sampling, the sampling bias, strict decoding and the mod-251 masking conversions.

**Answer.** The technical case holds: the same security and sizes, fewer moving parts, and faster on NEON and on x86 with or without GFNI (measured end to end). Section 8 records the go/no-go check against the four conditions of Section 7, and all four are now met: condition 1 (constant-time multiplication, now enforced by `audit_asm.py` on every CI target), 2 (the structural cryptanalysis over F₂₅₆), 3 (the Lean work) and 4 (the platforms without carry-less multiply, measured end to end on x86 without GFNI; Cortex-M3 is still a static estimate). The answer is therefore **go**, with the caveats of Section 8. **The migration is done** (Section 9): `bivine-kem` v3.1 works over GF(2⁸). Each claim below is labelled **measured** (a script or benchmark was run) or **argued** (reasoning only).

| | F₂₅₁ (today) | F₂₅₆ = F₂[x]/(x⁸+x⁴+x³+x+1) |
|---|---|---|
| Estimated security, sizes, parameters | — | Identical (measured: the Support Minors costs do not depend on q) |
| Structural rank behaviour, Support Minors b = 1, 2 | Generic | Generic, in 42 of 42 toy instances (measured) |
| Σ rᵢMᵢ kernel (NEON, 1 thread) | 1× | 2.3–3.8× faster (measured) |
| Streaming encaps / decaps (1 thread, aarch64) | 1× | 2.8× / 3.3–3.5× faster than today's code; 1.30–1.39× / 1.81–2.03× against F₂₅₁ with a vectorized sampler (measured on an end-to-end skeleton within 1–6% of the real KEM, Section 3) |
| Streaming encaps / decaps (1 thread, x86 without GFNI) | 1× | 1.9–2.0× / 2.4–2.7× faster than today's code; 1.20–1.31× / 1.69–2.02× against F₂₅₁ with a vectorized sampler (measured on an Intel i5-12400T, PSHUFB backend, Section 3) |
| Masked decaps | 1× | About 1.7× faster (estimated from a profile). The A2B/B2A gadgets and Lean Theorems 77 and 78 go away. |
| One-time cost | — | About 3–4k Rust lines, 3 Lean modules, the inlean primitives, 35 Python scripts, KATs and challenges |

The scripts are in the repository: [f256/estimate.py](f256/estimate.py) (Table 1), [f256/descent.py](f256/descent.py), [f256/sm_rank_experiment.py](f256/sm_rank_experiment.py) and [f256/sm_rank_more.py](f256/sm_rank_more.py) (Section 3), the kernel benchmark crate [bench/f256_kernels](../bench/f256_kernels/) (Section 4) and the profile parser [bench/profile_attribution.py](../bench/profile_attribution.py). The raw `sample` profiles are not kept; [bench/README.md](../bench/README.md) says how to record new ones.

---

## 1. Security estimates (measured)

The table uses the functions of `analysis/security_estimator.py`, imported and not modified. The floor is min(Double-KKM cons, row-annihilator KKM cons) − log₂3. Sizes are computed directly: 1 byte per element in both fields, so pk = 33 + K·o² and ct = n².

| Set (o, n, K, r_E) | q | Double-KKM cons | Row-ann. KKM cons | **Floor** | Kernel C/Q | KS C/Q | Wedge | DFR bound | pk / ct (B) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 (52,156,101,40) | 251 | 140.00 | 141.30 | **138.41** | 337.5 / 178.1 | 434.9 / 227.7 | 198.9 | 2⁻²⁰⁷·² | 273,137 / 24,336 |
| | 256 | 140.00 | 141.30 | **138.41** | 338.6 / 178.6 | 436.4 / 228.4 | 198.9 | 2⁻²⁰⁸·⁰ | same |
| L3 (76,228,152,60) | 251 | 203.66 | n/a¹ | **202.07** | 498.6 / 259.4 | 627.8 / 324.9 | 251.6 | 2⁻²⁷¹·⁰ | 877,985 / 51,984 |
| | 256 | 203.66 | n/a¹ | **202.07** | 500.3 / 260.3 | 629.9 / 325.9 | 251.6 | 2⁻²⁷²·⁰ | same |
| L5 (102,306,202,82) | 251 | 268.32 | n/a¹ | **266.73** | 675.1 / 348.3 | 836.2 / 429.7 | 304.2 | 2⁻³³⁴·⁸ | 2,101,641 / 93,636 |
| | 256 | 268.32 | n/a¹ | **266.73** | 677.4 / 349.4 | 839.1 / 431.1 | 304.2 | 2⁻³³⁶·⁰ | same |

¹ At L3 and L5 (n − K = o and o + 2), the projected instance is too small for the KKM variant of the row annihilator. The quantum Support Minors version costs 380 bits at L3 and 517 bits at L5.

- `double_kkm_support_minors_cost` and the KKM part of `row_annihilator_cost` take q as an argument but never use it. The floor is therefore independent of q **by construction**. The attacks that guess field elements (kernel, Kipnis–Shamir, hybrid Support Minors) scale with log₂q and gain only 0.29% (8 / 7.97).
- The DFR bound (q/(q−1))²·q^(−2(o−r_E+1)) improves by 0.74 / 1.0 / 1.2 bits at L1 / L3 / L5. The gap o − r_E = 12 / 16 / 20 does not change: one less would miss the DFR ≤ 2^−(λ+64) rule by 0.01 bits with F₂₅₆ (0.7–1.2 bits with F₂₅₁).
- **Result.** Both fields give the same parameter sets, the same sizes and the same design-rule margins. The estimator cannot tell the two fields apart. The real question is whether the "generic" (Bardet–Gilard) rank behaviour also holds in characteristic 2. Section 2 tests that.
- *Note.* `ParamSet.bytes_per_elem` uses `(q-1).bit_length()`, so q = 256 counts one byte per element.

## 2. Attack surface in characteristic 2 and with subfields F₂, F₄, F₁₆

**Paper §1.2 (argued).** The odd/even distinction in §1.2 is about *quadratic* forms. With odd q a quadratic form has a symmetric polar form, which allows d = 1 reconciliation. With even q the polar form is alternating, which exposes Pfaffian MinRank and the exterior wedge attack. All three properties that §1.2 lists for the bipartite variant hold in every characteristic:

- xᵀMᵢx ≠ 0 on O_L and O_R;
- the contraction systems on ∧^{d_L} ⊗ ∧^{d_R} have the squared dimension;
- C has no symmetry or Pfaffian structure.

Symmetrising does not help an attacker either. O_Lᵀ(M + Mᵀ)O_R = (O_Rᵀ M O_L)ᵀ ≠ 0 in every characteristic. §3.1 lists "odd characteristic" as a reason for choosing F₂₅₁ but gives no argument for it. **The hypothesis holds.**

| Attack family | Characteristic 2 / subfield considerations | Status |
|---|---|---|
| Support Minors / MaxMinors | The Hilbert function of a generic determinantal ring does not depend on the characteristic: standard-monomial (straightening) bases exist over ℤ. Field equations x^q = x matter only at degree ≥ q, but b ≤ 8 ≪ 256. | Argued, and **measured** below |
| Combinatorial kernel | Cost q^(r_E⌈K/n⌉), independent of the characteristic | Argued, +0.3% bits |
| Kipnis–Shamir / invariant subspaces | Eigenvector search over F_q and its extensions. Characteristic 2 matters only for alternating matrices, whose characteristic polynomial is a square. The Mᵢ are not alternating. | Argued |
| Wedge / Schur–Macaulay | Exterior powers do not depend on the characteristic. Schur and Weyl modules differ when p ≤ |λ|, but the estimator already uses pure exterior powers, which are optimal (§4.4 item 2). | Argued |
| Row annihilator, multi-ciphertext compound, bilinear dual | Linear algebra plus ∧^(r_E+1), independent of the characteristic | Argued |
| "Frobenius" in §4.4 item 7 | This is the Frobenius *companion* (rational canonical) form, a linear-algebra normal form, not the field automorphism. It does not depend on the characteristic. | Argued |
| Field automorphism σ: x ↦ x² | σ(C) is a MinRank instance with secrets σ(O_L), σ(O_R) and σ(r). These are related to the originals only F₂-linearly, so using C and σ(C) together amounts to a descent to F₂ (next row). Trace-moment distinguishers lose information in characteristic 2, because tr(W²) = tr(W)². | Argued |
| Weil descent to F₁₆ / F₄ / F₂ | The descended instance is (dn × dn, dK unknowns, rank d·r_E) with d = 2, 4, 8. At L1 the Double-KKM cost rises from 140.0 to 260.0, 499.5 and 985.1 bits (b ≤ 4). The kernel attack stays at 339–347 bits. Descent only helps the defender. | **Measured** (`descent.py`) |
| Subfield structure | Secrets are uniform over F₂₅₆. Pr[O_L is F₁₆-rational] ≈ 2^(−4ov) = 2^(−21,632) at L1. The F₁₆-subfield subcode of the public span has expected F₂-dimension max(0, 8K − 4n²) = 0. The implementation must sample over all of F₂₅₆. | Argued |

**Experiment (measured, `f256/sm_rank_experiment.py` and `f256/sm_rank_more.py`).**

- *What was built.* Homogeneous Support Minors Macaulay matrices over F₂, F₄, F₁₆ and F₂₅₆ (polynomials 0x3, 0x7, 0x13, 0x11B) and over F₇ and F₂₅₁. Each was built for a planted bipartite instance generated with the BiVine key generation (the check O_Lᵀ M O_R = 0 is asserted) and for a uniform-key instance. The rank was computed exactly.
- *b = 1 results.* Configurations (o, K, r_E, n′) = (3, 6, 2, 9), (4, 8, 3, 8) and (4, 8, 3, 9), with up to 1512 × 756 matrices, 3 seeds each. Every rank equals #monomials − 1 (unique solution) in every field, for bipartite and uniform keys alike.
- *b = 2 results.* Configurations (3, 6, 2, 5) and (4, 8, 3, 6), with up to 1620 × 900 matrices and 3–13 seeds. All instances over F₄, F₁₆, F₂₅₆ and F₂₅₁ reach the generic rank: 42 of 42 at q = 256.
- *Only deviation.* Only F₂ deviates: a rank deficit of 3 in 1 of 13 bipartite and 3 of 13 uniform instances. This is a small-field effect that does not depend on the trapdoor.
- **Limits.** Only Support Minors at b ≤ 2 was tested, on toy sizes. The repo's other structural tests were not re-run over F₂₅₆: ADV-1 at b = 3, the decision distinguishers, the Kipnis–Shamir break at r = 2, and the multi-ciphertext compound attack. The scripts hard-code `% 251`.

## 3. Performance (aarch64, Apple M5 Pro)

**Benchmark (measured).** The crate is [bench/f256_kernels](../bench/f256_kernels/), standalone and single-threaded. Every NEON kernel is checked bit-exact against a scalar reference.

- *F₂₅₁ kernels.* Copied from `simd.rs` and `field.rs`.
- *GF(2⁸) kernels.*
  - **TBL**: two 16-entry nibble tables per coefficient, built in constant time with one PMULL pair, then `vqtbl1q_u8` into u8 accumulators.
  - **PMULL**: `vmull_p8`, either XOR-accumulated lazily into u16 and reduced once, or reduced immediately.
- *Reduction polynomial.* Reduction uses two nibble tables on the high byte. The polynomial is 0x11B, chosen because:
  - no irreducible trinomial of degree 8 exists, and 0x11B and 0x11D have the smallest possible tail degree (4), so every choice needs the same two-round reduction;
  - 0x11B is the polynomial that is hard-wired into x86 GFNI `gf2p8mulb`;
  - all the masked AES S-box literature uses it.
- *Measurement conditions.* The machine was shared (load average 15–38). Each figure is the best of 40 samples, and ratios are given as ranges over 4 runs.

| Kernel (ns per element, n = 156 / 228 / 306, hot cache) | F₂₅₁ (current) | GF(2⁸) |
|---|---|---|
| axpy (the Σ rᵢMᵢ inner loop) | 0.070 / 0.064 / 0.058 (u32 accumulator) | TBL 0.050 / 0.038 / 0.030; PMULL-lazy 0.059 / 0.045 / 0.040 |
| Row elimination (Gauss–Jordan) | 0.104 / 0.094 / 0.087 (u16 Barrett) | PMULL + reduce 0.062 / 0.052 / 0.050 |
| Dot product (variable × variable) | 0.051 / 0.029 / 0.025 | PMULL 0.058 / 0.042 / 0.033 (about equal) |
| Final reduction | 0.36 (scalar Barrett, as in `kem.rs`) | None (TBL) / 0.04–0.10 (PMULL-lazy) |

| Encaps-shaped work, 1 thread | F₂₅₁ | GF(2⁸) TBL | Speed-up (range) |
|---|---:|---:|---:|
| Σ rᵢMᵢ with pre-expanded Mᵢ, L1 / L3 / L5 | 0.130 / 0.519 / 1.357 ms | 0.054 / 0.170 / 0.439 ms | 2.3–2.6× / 2.9–3.1× / 2.6–3.1× |
| Gauss–Jordan, 3n × (K+1), one branch, L1 / L3 / L5 | 0.336 / 0.811 / 1.686 ms | 0.276 / 0.604 / 1.160 ms | 1.1–1.5× |
| SHAKE256 for (r, U, V), L1 | 741 permutations (8 B per element) | 93 permutations (1 B per element) | 8× |
| Public expansion, L1 (2.18 M elements): the `squeeze_fp_public` rejection loop | 1.7–2.1 ms | memcpy 0.04 ms; 2% fewer SHAKE128 permutations | — |

**Profile of the real crate (measured).**

- *Setup.* `BiVine-KEM-128` on 1 thread (`--no-default-features --features std`). [`profile_target`](../crates/bivine-kem/examples/profile_target.rs) loops one operation and macOS `sample` records it for 9 s; [profile_attribution.py](../bench/profile_attribution.py) gives inclusive times, and self times come from the same call tree. The machine was loaded (load average about 25), so the absolute times are indicative. The estimates below use only the fractions.
- *Single-thread times.* Encaps (streaming) 4.66 ms, decaps 13.1 ms, masked decaps 142 ms.
- *Encaps.* The scalar rejection loop (self time of `squeeze_fp_public_4`) takes **46%** of streaming encaps. SHAKE128 takes 29%, `pk_hash` 10%, U/V sampling 4% and Σ rᵢMᵢ only **4%**.
- *Decaps.* Rejection takes 35%, SHAKE128 22%, `ct_solve_unique` 13% and building the systems (`columns_from_blocks` and the streaming passes) 17%.
- *Correction to the premise.* Encaps is dominated by Σ rᵢMᵢ only with a pre-expanded key. Streaming encaps is dominated by public-matrix expansion.

**End-to-end impact (estimated).** These figures combine the profile fractions with the kernel speed-ups above.

- *Streaming, L1.* Encaps drops from 4.7 to about 2.2 ms (about 2.1×) and decaps from 13.1 to about 7.5 ms (about 1.7×). The rejection loop goes, U/V sampling needs 8× fewer permutations, Σ rᵢMᵢ and Gauss–Jordan get the kernel speed-ups above, and everything else is unchanged.
- *Where the streaming gain comes from.* Most of it is the removed rejection loop. A vectorized F₂₅₁ rejection sampler, which has not been written (TBL compaction at about 0.15 ns per byte, assumed), would bring F₂₅₁ to about 2.9 ms and 9.3 ms. F₂₅₆ would then be ahead by only about 1.3× and 1.2×.
- *Pre-expanded encaps, L1.* About 0.48 ms drops to about 0.20 ms (about 2.4×).
- *Pre-expanded decaps.* About 1.2–1.3× faster.

**End-to-end impact (measured, December 2026).** `cargo run --release -- e2e` in [bench/f256_kernels](../bench/f256_kernels/) runs an operation-faithful skeleton of streaming encaps and decaps, single-threaded, in each field. Its F₂₅₁ version runs within 1–6% of the real `bivine-kem` (calibration 0.94–1.00) and is bit-exact against it, implicit rejection included. Apple M5 Pro, best of 25 interleaved rounds at a load average of about 6, in ms:

| Variant | L1 encaps | L1 decaps | L3 encaps | L3 decaps | L5 encaps | L5 decaps |
|---|---:|---:|---:|---:|---:|---:|
| Real `bivine-kem` (std, no `parallel`) | 3.53 | 9.27 | 11.20 | 27.15 | 30.04 | 65.83 |
| F₂₅₁ skeleton, scalar sampler (today) | 3.48 | 8.74 | 11.15 | 26.65 | 28.86 | 64.78 |
| F₂₅₁ + vectorized sampler (fair baseline) | 1.78 | 5.35 | 5.42 | 15.33 | 13.66 | 35.97 |
| F₂₅₁ + vectorized sampler + column-major Gauss–Jordan | 1.78 | 4.61 | 5.42 | 13.65 | 13.66 | 32.40 |
| GF(2⁸), NEON TBL + PMULL | 1.28 | 2.63 | 4.02 | 8.03 | 10.47 | 19.83 |
| GF(2⁸), NEON TBL, x86 schedule (no variable × variable products) | 1.28 | 2.67 | 4.02 | 8.33 | 10.51 | 20.91 |

- *The estimate above was too cautious for decaps.* Against the fair baseline, GF(2⁸) is 1.30–1.39× faster for encaps (the estimate said 1.3×) but 1.81–2.03× for decaps (the estimate said 1.2×). The constant-time column-major Gauss–Jordan (2.0–2.3× faster in GF(2⁸) than the same algorithm in F₂₅₁), the FO checks and the first pass all gain, not only the solve.
- *The vectorized F₂₅₁ sampler is worth having on its own.* It halves F₂₅₁ encaps (3.48 → 1.78 ms at L1) and cuts decaps by about 40%, and it can go into `bivine-kem` independently of the field decision.
- *x86 schedule.* Restructuring every variable × variable product into scalar × vector form, as x86 without GFNI needs, costs 1–5% on NEON.
- *After the constant-time barrier fix of condition 1* (re-run at commit `b6167a1`, best of 25 interleaved rounds, load average 5–7):
  - L1 and L3 times are within ±1.3% of the table, every row included.
  - At L5 every row ran 3–11% faster, F₂₅₁ included: that is the shared machine, not the fix.
  - GF(2⁸) TBL + PMULL is 1.35–1.40× faster for encaps and 1.85–2.05× for decaps than the fair baseline.
  - The column-major solve is 1.99–2.28× faster than in F₂₅₁.
  - The table above stands.

**x86-64 (measured, December 2026).** The same skeleton on an Intel Core i5-12400T (Alder Lake, AVX2 and GFNI, no AVX-512; Debian 13, Rust 1.101, `powersave` governor, pinned to one core, load average below 1), default build with run-time feature detection, best of 25 interleaved rounds, in ms. The PSHUFB rows are what an x86 CPU without GFNI runs; the run with GFNI hidden (`F256_NO_GFNI=1`) gave the same PSHUFB figures within 1%. The F₂₅₁ skeleton is within 1% of the real KEM here (calibration 0.991–0.998).

| Variant | L1 encaps | L1 decaps | L3 encaps | L3 decaps | L5 encaps | L5 decaps |
|---|---:|---:|---:|---:|---:|---:|
| Real `bivine-kem` (std, no `parallel`) | 4.87 | 13.56 | 15.08 | 38.75 | 35.59 | 87.29 |
| F₂₅₁ + vectorized sampler (fair baseline) | 3.23 | 10.13 | 9.56 | 27.78 | 22.26 | 60.51 |
| F₂₅₁ + vectorized sampler + column-major Gauss–Jordan | 3.23 | 8.72 | 9.56 | 24.54 | 22.26 | 54.32 |
| GF(2⁸), PSHUFB (AVX2, no GFNI) | 2.47 | 5.00 | 7.79 | 15.23 | 18.59 | 35.83 |
| GF(2⁸), GFNI (AVX2) | 2.43 | 4.53 | 7.79 | 13.75 | 18.52 | 32.49 |

- *Without GFNI,* GF(2⁸) is 1.20–1.31× faster for encaps and 1.69–2.02× for decaps than the fair baseline, and 1.52–1.74× for decaps against F₂₅₁ with the same column-major Gauss–Jordan. GFNI adds about 10% to decaps and nothing to encaps, which is dominated by SHAKE128.
- *A native build* (`-C target-cpu=native`) makes everything 2–9% faster (F₂₅₁ gains more) and lowers the GF(2⁸) speed-ups by at most 0.08.
- *The vectorized F₂₅₁ sampler* cuts F₂₅₁ encaps by a third (4.87 → 3.23 ms at L1) on x86, and the column-major Gauss–Jordan cuts decaps by another 10–14%.
- *After the constant-time barrier fix of condition 1* (re-run on the same machine at commit `c281e31`): the GF(2⁸) rows moved by −0.2% to +1.0%, within the noise of the unchanged F₂₅₁ rows (−0.5% to +1.1%). PSHUFB is then 1.21–1.30× faster for encaps and 1.68–2.01× for decaps. The table above stands ([condition4.md](../bench/f256_kernels/condition4.md), Section 4.5).

**x86 (argued here; measured in Section 8 and [condition4.md](../bench/f256_kernels/condition4.md), Section 4.5).**

- *Current F₂₅₁ AVX2 kernel.* `axpy_u32` widens to u32 and multiplies with `_mm256_mullo_epi32`, 8 lanes per iteration. Both operands are below 2¹⁶, so LLVM emits `vpmaddwd` (1 µop) rather than `vpmulld` (2 µops); the disassembly of `bench/f256_kernels` confirms it.
- *GFNI.* `vgf2p8mulb` does 32 (VEX) or 64 (EVEX) products per instruction with 0x11B built in. This makes both axpy and variable × variable products about 4–8× cheaper. GFNI is available on Intel Ice Lake and later, on Alder Lake, and on AMD Zen 4 and later.
- *Without GFNI* (Skylake to Comet Lake, Zen 1–3).
  - `vpshufb` nibble tables handle scalar × vector products at about 2× the current speed.
  - Variable × variable products (Y = O_LᵀCO_R, Mᵢxⱼ, UVᵀ) have no cheap instruction. They need restructuring into scalar × vector form, or bit-slicing.
- *Measured kernels.* Section 8 and [condition4.md](../bench/f256_kernels/condition4.md) give the GitHub Actions results for the PSHUFB and GFNI kernels.
- **Cortex-M3/M4 (bare metal)** has no carry-less multiply. The static estimate in [condition4.md](../bench/f256_kernels/condition4.md) (instruction counts from the compiled listing times the Cortex-M3 TRM timings, not a measurement) puts a single GF(2⁸) multiply at 38 cycles against 14–16 for F₂₅₁. GF(2⁸) is 1.35–1.55× slower in axpy and 1.7–2.2× slower in variable × variable dot products (bit-sliced), but 1.6–1.9× faster in Gauss–Jordan row elimination. Because Keccak dominates on M3, dropping the rejection loop and the 8-byte secret sampling outweighs the slower axpy: streaming L1 encapsulation comes to about 0.88× the F₂₅₁ cycles. Hardware cycle counts are still needed.
- Every path must avoid log/exp tables, because they are secret-indexed loads.

## 4. Masking (measured profile, argued design)

**Shares.** With q = 2⁸, additive shares are XOR shares. The output bytes of the masked SHAKE are therefore valid field shares, and field shares can be absorbed directly.

**Where masked decaps spends its time today (L1, same profile as Section 3).**

- *U′/V′ derivation.* `squeeze_fp_secret_masked3` takes **36%**. B2A (`one_bit_b2a_3share_fp`) is 7% and masked Keccak squeezing 13%, because each element costs 8 masked bytes. Mask randomness drawn inside the derivation is 27% of the total.
- *Masked RREF.* `ct_masked_right_nullspace_fixed3` takes 27%, of which mask randomness is 16% of the total.
- *Zero check.* The A2B zero check (`a2b_fp251_x64_planes3`) takes 2%.
- *Mask randomness.* The SHAKE256×2 generator behind `MaskRng` takes 53% inclusive. `next_fp` draws 8 bytes per F₂₅₁ mask; an F₂₅₆ mask is 1 byte. About 13 points of the 53 are bit masks for the masked Keccak (`sec_and3_u64`), which do not change.
- *Estimate.* Removing B2A and the A2B zero check and cutting both the field-mask randomness and the masked squeezing of U′/V′ by 8× saves about 40–45% of the time: masked decaps would take about 55–60% of today's time (about 1.7×).

| Component | With F₂₅₆ |
|---|---|
| `sec_add_mod251_x64_3share` (9-bit adder, `+5`, mux; 30 `sec_and3` per 64 lanes) | **Removed** |
| `a2b_fp251_x64_planes3`, `a2b_fp251_slice3`, `a2b_fp251_bit3` (r̂ → hash, kernel flags) | **Removed**: shares are already Boolean; only a share-wise bit transpose remains |
| `a2b_fp251_zero_and_poison3` | **Simplified** to two OR/AND trees over bit planes, keeping the lane counters, re-sharing and keyed poison. About 24 instead of 144 `sec_and3` per 64 lanes. |
| `b2a_u64_mod251_3share`, `sec_add3_u64_carry` (Kogge–Stone), `one_bit_b2a_3share_fp` | **Removed**. 24,960 conversions per masked decaps at L1 |
| `MaskedShake256::squeeze_fp_secret_masked3` | **Simplified** to a plain masked squeeze of 1 byte per element: about 184 masked Keccak-f calls instead of about 1,470 at L1 |
| `MaskRng::next_fp` / `fill_fp` (64-bit draw, then mod 251) | **Simplified**: 1 byte per mask, so 8× less randomness for every ISW gadget |
| `isw_inv_and_nz3` (x^249 and x^250: 13 ISW multiplications) | **Replaced** by x^254 (4 ISW multiplications, squarings done share-wise because they are linear, plus SNI refresh: Rivain–Prouff with the Coron–Prouff–Rivain–Roche fix). The nonzero test becomes an OR tree over the 8 bits, and the resulting bit is already a field share. |
| `isw_mul3_ref`, `isw_refresh3_fp`, `isw_dot3_ref`, `isw_mul_proj_mat3`, masked Freivalds | **Same structure**, with XOR instead of ±mod 251 and a constant-time GF(2⁸) multiply (PMULL/TBL/GFNI or bit-sliced) |
| `sec_and3_u64`, `sec_mux3_*`, `keccak_f1600_masked3`, the control-flow sponge, fault selectors | Unchanged |

**New gadgets needed.**

- constant-time ISW over GF(2⁸);
- masked x^254;
- a bit-sliced masked OR-tree nonzero test;
- share-wise squaring and Frobenius.

All four are standard from AES masking, and tools such as maskVerif support Boolean and GF(2ⁿ) circuits directly.

**Lean (`MaskedProbingSecurity.lean`).**

- *Removed.* `a2b_mod251_add5_exact`, `a2b_3share_mod251_two_step_exact` (Thm 78), `one_bit_b2a_3share_mod_q_exact` (Thm 77) and `one_bit_b2a_mod_q_first_order_probing_secure`.
- *Restated over (ℤ/2)⁸.* These are stated over `Fin q` with modular addition. GF(2⁸) addition is XOR, not ℤ/256, so they must be restated for a general finite abelian group. The work is mechanical: the bijection-counting proofs carry over.
  - `hitCount_modAdd` and `hitCount_modSub`;
  - `additive_share_uniform_marginal` and `refresh_shares_uniform_marginal`;
  - `isw_mul_first_order_probing_secure` and `isw_cross_wires_secret_independent`;
  - `finSumNat_mod*_inv` and `refresh_and_isw_mul_1sni`;
  - `masked_dummy_blend_output_1sni`.
- *Replaced by the x^254 chain.* `fermat_squaring_refresh_1sni_probing_secure` and `fermat_chain_1sni_inductive`.
- *Unchanged.* Theorems 76, 79, 80, 80b, 80c and 81.

## 5. Migration cost

This is the estimate made before the migration; Section 9 records what was done. Line counts are from when this evaluation was written. `decaps_core.rs` and `ct.rs` would change too.

| Component | Change | Rough size |
|---|---|---|
| `field.rs` (584 lines) | New `Fp`: XOR add, constant-time multiply, x^254 inverse; no Barrett, `fold16` or strict decoding | Rewrite, about 250 lines |
| `simd.rs` (737) | NEON TBL/PMULL, AVX2 PSHUFB, a GFNI path, constant-time scalar fallback | Rewrite, about 700 lines |
| `xof.rs` (1516) | Remove `squeeze_fp_public{,_both,_4}` and `squeeze_fp_secret_ct` | About −200 lines |
| `kem.rs` (2156), `baremetal.rs` (1481), `decaps_core.rs` | About 95 lines using `axpy_u32`, `Fp::from_u32`/`from_u64` or `*_u32_len` move to u8 XOR accumulators; scratch sizes `*_u32_len` change; parallel partial sums become XOR; negations become no-ops | About 400–600 lines touched |
| `masked.rs` (5009) | Delete the A2B/B2A family (about 600 lines); port the ISW gadgets, inversion and nonzero test; update tests and the TVLA harness | About 1,000–1,500 lines touched, net −500 |
| `linalg.rs` (757), `params.rs`, `pke.rs`, `domain.rs` | Mostly generic; version and tag bump; sizes unchanged | Small |
| Tests, examples, KAT | Remove the 0xFB–0xFF decoding tests; port `high_bit_attacks.rs` (30 references to 251) and `wiedemann_calibration.rs`; regenerate the KAT file and the 11 challenges | Medium |
| Lean `Field251Barrett.lean` (342) | Replaced by a GF(2⁸) field and kernel lemmas. Without Mathlib, `CommRing GF256` (associativity of carry-less multiplication mod 0x11B) is the hardest item. `decide` over 256³ cases is impractical, and `native_decide`/`bv_decide` add the `ofReduceBool` trust step. | About 300–600 lines |
| Lean `EndToEndComposition.lean` (232), `MaskedProbingSecurity.lean` (1225) | Field instance; theorems as listed in Section 4. The other 12 modules are generic. | About 400 lines |
| `bivine-inlean` (`lib.rs` 982, `decaps_refinement.rs` 961) | 15 of the 21 scalar primitives change. Removed: `barrett*` and `a2b3ShareAdd5`. Become trivial: `fpAdd` and `fpSub` (XOR). Ported to GF(2⁸): `fpMul`, `fpInv`, `isw*` and `ctRowElimStep`. In `decaps_refinement.rs`: `fold16*` removed; `ctDotSlice` and `ctProjectY` ported. Regenerate `.inlean/`. | About 1,000 lines |
| `analysis/` | 35 of 36 scripts hard-code 251 (330 lines). They need a field abstraction, because GF(2⁸) arithmetic is not `% q`. `differential_test.py` must be rewritten bit for bit. | Medium to large |
| `scripts/audit_asm.py` | New rules: no secret-indexed loads (no log/exp tables), no secret-keyed predication or single-bit branches. *Done: [scripts/ct_audit.py](../scripts/ct_audit.py), Section 8* | Small |
| SPEC §1, §4, §5.2–5.3, §6.4, §7; paper §1.2, 3.1, 3.2, 4.1, 4.2, 5.1, 6; QROM proof | Remove strict decoding, both sampling algorithms and the R_∞ sampling-bias paragraph; state the polynomial; refresh DFR numbers (+0.7 to +1.2 bits) and kernel/KS numbers (+0.3%) | Medium |

## 6. What is gained beyond speed

The specification gets shorter and safer:

- every byte is a valid element, so there is no strict-decoding rule (0xFB–0xFF) and no strict-decoding failure mode;
- both sampling algorithms reduce to `squeeze`;
- the sampling-bias factor R_∞ ≤ 1 + 2^−39.7 of the QROM proof becomes exactly 1;
- the costliest and most fragile masking gadgets disappear, together with their Lean theorems.

The F₂₅₆ alternating comparison row in paper Table 4 shows that the estimator already treats q = 256 as a normal choice.

## 7. Recommendation

**Switch to F₂₅₆ with the AES polynomial 0x11B, but only if all four conditions below hold.** Do it as part of the v3 break already in progress: the parameter sets, SPEC and KATs change anyway, so there is no extra compatibility cost.

1. **Constant-time multiplication on every path.** Use TBL, PSHUFB, PMULL, GFNI or bit-slicing, never log/exp tables, and enforce this in `audit_asm.py`. *(Done since: Section 8.)*
2. **Re-run the structural cryptanalysis over F₂₅₆** after adding a field abstraction to `analysis/`: Support Minors ranks at b = 1–3 (ADV-1), the decision distinguishers, the Kipnis–Shamir break at r = 2, and the multi-ciphertext compound attack. The toy check here covers only Support Minors at b ≤ 2. It found no deviation at q ≥ 4, but it is not a substitute. *(Done since: Section 8.1, no deviation.)*
3. **Accept the Lean work.** Building a GF(2⁸) `CommRing` without Mathlib is real effort. Schedule it before Lean and inlean grow further.
4. **Measure the platforms without carry-less multiply** (x86 without GFNI, Cortex-M3/M4) before promising speed-ups there.

**Why switch.**

- Security is neutral by every estimate and experiment.
- Sizes and parameters are identical.
- NEON and x86 with and without GFNI are faster (measured: Sections 3 and 8).
- Masked decaps is about 1.7× faster (estimated), and the A2B/B2A layer goes away entirely.

**Fallback.** If conditions 3 or 4 cannot be met now, stay on F₂₅₁ and vectorize the public rejection sampler. That alone recovers most of the streaming encaps and decaps speed-up, because the scalar loop is 35–46% of single-thread time. It does not recover the masking simplifications.

## 8. Go/no-go check (December 2026)

The four conditions of Section 7 were checked before any migration work (Section 9 records the migration).

| Condition | Status | Evidence |
|---|---|---|
| 1. Constant-time multiplication on every path | **Met (enforced in CI)** | Every GF(2⁸) kernel in [bench/f256_kernels](../bench/f256_kernels/) uses TBL, PSHUFB, PMULL, GFNI or bit-slicing; none uses log/exp tables. `audit_asm.py` now enforces it with the rules of [scripts/ct_audit.py](../scripts/ct_audit.py) ([condition4.md](../bench/f256_kernels/condition4.md), Section 5): no address computed from loaded data (through registers and flags), no gathers, no 256/512-byte tables, no load or store predicated on data on Cortex-M3, and no branch on a single bit of data. CI applies them on every push to the production crate and to the GF(2⁸) kernels on x86-64 (AVX2, GFNI, PSHUFB), aarch64 Linux and macOS (NEON) and thumbv7m. Each run includes a negative self-test that must catch a log/exp multiply, an S-box, a flag-indexed compaction, a bit branch, a predicated store and a gather. Kernels: 0 findings and no exceptions on all four targets (measured). The rules found one real problem: on aarch64-unknown-linux-gnu, LLVM's select-to-branch optimization had turned the masked scalar multiply into one branch per bit of the data (1,340 sites in the NEON and portable backends; the macOS and x86 builds were branch-free). The barriers now go on the masks, and the count is 0. Production crate: 0 findings, with five exceptions that each name why their data is public. |
| 2. Structural cryptanalysis over F₂₅₆ | **Met (toy scale): no characteristic-2 deviation** | [f256/structural.py](f256/structural.py) ports the four experiments onto [fields.py](fields.py) and runs each over F₂₅₁ as the control and over GF(2⁸) mod 0x11B (measured; about 15 s, exit 0). Section 8.1 has the results. |
| 3. Lean work | **Met** | GF(2⁸) mod 0x11B is a proved `CommRing` with inversion ([lean/BiVineProof/GF256.lean](../lean/BiVineProof/GF256.lean); the field laws are proved structurally, without `native_decide`). The end-to-end, FO and RREF results are restated over GF(2⁸) (`GF256Composition.lean`), and XOR masking (uniformity, refresh, 2- and 3-share ISW) is proved (`GF256Masking.lean`): 87 → 109 headline theorems. The inlean crate gains 11 verified GF(2⁸) functions (35 → 46), including the two constant-time Gauss–Jordan routines with the F₂₅₁ soundness and decapsulation-composition proofs carried over. What remains belongs to the migration itself: a GF(2⁸) SIMD lane model, and differential tests against a GF(2⁸) `bivine-kem`, which does not exist yet. |
| 4. Platforms without carry-less multiply | **Cortex-M3: provisionally met** as "no regression" (static estimate, about 0.88× the cycles for streaming L1 encapsulation; hardware counts still needed). **x86 without GFNI: met** (measured on an Intel i5-12400T, PSHUFB backend; [condition4.md](../bench/f256_kernels/condition4.md), Section 4.5). Σ rᵢMᵢ is 4.5–6.1× faster than F₂₅₁ AVX2. The constant-time column-major Gauss–Jordan is 2.15–2.29× faster than the same algorithm over F₂₅₁ (and 5.8–7.6× faster than today's `ct_solve_unique`), clearing the ≥ 1.0× bar; the old per-row-table design is still 0.76–1.00×. Variable × variable products are still 4.3–5.6× slower, but decaps no longer uses them. End to end: encaps 1.20–1.31× and decaps 1.69–2.02× faster than F₂₅₁ with a vectorized sampler. The slow GFNI Gauss–Jordan of the first run is gone (0.92–1.23× in the old design, 2.60–2.92× column-major), confirming the `memcpy`-tail diagnosis. | [condition4.md](../bench/f256_kernels/condition4.md), Sections 1, 2 and 4.3 |

**Decision: go. All four conditions are met.** Condition 1 is now enforced in CI (above). The structural experiments behave the same in characteristic 2, the Lean field, masking and Gauss–Jordan proofs exist over GF(2⁸), and end to end GF(2⁸) is faster on both aarch64 and x86 without GFNI (decaps 1.7–2.0× against F₂₅₁ with a vectorized sampler, encaps 1.2–1.4×). These speed-ups were re-measured after the constant-time barrier fix of condition 1, on both the M5 and the i5-12400T, and are unchanged (Section 3). Two caveats go with the decision.

- **Cortex-M3 is a static estimate.** Do not promise a speed-up there until it is measured on hardware.
- **Other secret-dependent branches are counted, not enforced.** Only branches on a single bit of data fail the audit.

The column-major Gauss–Jordan went into `bivine-kem` with the migration (Section 9); the vectorized F₂₅₁ sampler is moot, since GF(2⁸) has no rejection sampling.

### 8.1 Condition 2: the structural experiments over GF(2⁸) (measured)

`python3 analysis/f256/structural.py` runs each experiment over F₂₅₁ (the control) and over GF(2⁸). Where the original used a small odd field to make a 1/q bias visible, the port adds characteristic-2 fields of about the same size. A deviation would be a quantity that agrees for BiVine and uniform keys over F₂₅₁ but not over GF(2⁸), or an attack whose outcome changes between the fields. The script asserts that none occurs.

| Experiment | Original | Result over GF(2⁸) |
|---|---|---|
| **E1.** Support Minors Macaulay ranks at b = 1, 2, 3 (ADV-1) | `advanced_cryptanalysis.py`, b = 3 only, one instance | Two instances, (o, n, K, r_E) = (2, 6, 4, 1) and (3, 9, 6, 1), n′ = 3–5, three keys each, also over GF(16). BiVine ranks equal uniform ranks in every case, and the ranks are the same in all three fields: always the number of unknowns minus one (for example 335 of 336 at b = 3, n′ = 4 on the second instance). |
| **E2.** Decision distinguishers D1–D4 | `novel_attacks_1_to_4.py`, Avenue 1, over q = 31, 7, 11, 251 | **D1** (factor pattern of χ(M₀⁻¹M₁), q = 31, 32, 251, 256): at n = 2o BiVine's polynomial is never irreducible, in every field, because of the degree-o factor that Kipnis–Shamir uses; at n = 2.5o and 3o, \|z\| ≤ 2.1 everywhere. **D2** (pencil singularity, q = 3, 4, 5, 7, 8, 11, 13, 16, 17, 2,000 samples): every field shows a large bias at n = 2o, none at n = 3o, and a small bias at n = 2o + 1. That last one is about q⁻² in every field: with 20,000 samples (`--d2-scaling 20000`), bias × q² is 1.05, 0.99, 1.08, 0.90, 0.93 and 1.29 (± 0.07 to 0.17) at q = 7, 8, 11, 13, 16, 17, so characteristic 2 is in line. **D3** (trace moment, q = 11, 16, 8): χ² below the 99% point for BiVine and uniform in every field. **D4** (associative closure): parabolic at n = 2o and the full matrix algebra at n > 2o, the same over F₂₅₁ and GF(2⁸). |
| **E3.** Kipnis–Shamir invariant-subspace key recovery | `challenge_breaker.py`, breaker 3 | Recovers both secret subspaces of 15 of 15 keys at r = 2 (o = 4 to 12) in both fields, and 0 of 6 at r = 3. The port factors χ with multiplicities, which the original did not need over F₂₅₁. |
| **E4.** Multi-ciphertext compound attack (3A) | `novel_attacks_1_to_4.py`, 3A at o = 3, n = 6 | Identical in both fields: at K = 6 the kernel is one-dimensional and gives the secret Plücker coordinates; at K = 3 the kernel has dimension 28; on the added n = 3o instance (o = 2, n = 6, K = 4) it has dimension 87 and recovers nothing. |

**Limits.**

- *Toy scale.* The instances are those of the originals (n ≤ 24) plus one larger Support Minors instance. Behaviour at the parameter sets is inferred from the toy runs, as it is over F₂₅₁.
- *Scope.* This is the list of condition 2, not every script in `analysis/`. The Rust attack examples were ported with the migration (Section 9); the other Python experiments are F₂₅₁ only.
- *The n = 2o + 1 pencil bias.* D2 found a bias the F₂₅₁ experiment had not reported, in every characteristic. Each Mᵢ maps the o-dimensional O_R into the (o+1)-dimensional O_L^⊥; when that (o+1) × o block loses rank, which happens with probability about q⁻², the pencil is singular. At q = 251 or 256 it is about 10⁻⁵, and every parameter set has n = 3o (v = 2o, not o + 1), where D2 shows nothing.

## 9. The migration (December 2026)

`bivine-kem` v3.1 works over GF(2⁸) mod 0x11B. It is wire-incompatible with v3.0: the parameter sets, sizes and security estimates are unchanged, but every key, ciphertext and KAT changes.

### 9.1 What changed

| Component | Lines (F₂₅₁ → GF(2⁸)) | Change |
|---|---|---|
| `field.rs` | 591 → 513 | `Fp(u8)`: XOR add; multiply by masked 32-bit products followed by a reduction mod 0x11B (on RISC-V without the M extension, masked shift-and-XOR instead, since `__mulsi3` is variable time); inverse as x²⁵⁴. Barrett, `fold16` and strict decoding are gone. |
| `simd.rs` | 737 → 1,363 | Nibble-table multiply (`MulTab`) with NEON TBL/PMULL, AVX2 PSHUFB, GFNI and a portable SWAR backend. Temporary tables are wiped after each use. |
| `xof.rs` | 1,518 → 1,320 | Rejection sampling is gone: `SampleFp` is a plain squeeze, one byte per element. |
| `decaps_core.rs` | 816 → 1,053 | The column-major constant-time Gauss–Jordan (`ct_solve_colmajor`) is the decaps solver. Decaps builds both kernel systems column-major and solves them in place; `ct_solve_unique` is a wrapper that transposes a row-major system first. |
| `kem.rs`, `baremetal.rs` | 1,557 → 1,136, 951 → 837 | The u32 accumulators and their scratch are gone; partial sums are XOR, and negations disappear. R = (S_Lᵀ L + Q) S_R + S_Lᵀ P has no sign. |
| `masked.rs` | 5,011 → 4,780 | XOR shares, so the A2B/B2A conversions are gone. The ISW gadgets, the inversion (a Rivain–Prouff chain for x²⁵⁴) and the nonzero test are ported; bit-slicing works per share with a refresh afterwards. |
| `params.rs` | | `validate` caps K at 254, the solver's limit. |
| Tests, examples, KATs | | Byte-range tests now check that every byte parses and that a changed byte decapsulates to the rejection key. The attack examples (`high_bit_attacks.rs`, `wiedemann_calibration.rs`, `novel_attack_avenue5.rs`) use characteristic-2 methods: trace-based equal-degree splitting, the x²⁵⁶ Frobenius, derivatives mod 2. The KAT files and the 11 challenges are regenerated; the Chal-31 commitment matches an independent Wiedemann solve. |
| `bivine-inlean` | 35 F₂₅₁ + 11 GF(2⁸) → 27 functions | The F₂₅₁ functions (Barrett, `fold16`, A2B, the F₂₅₁ solvers) are removed. The 27 GF(2⁸) functions all have a `bivine-kem` counterpart now, including `clmul8` and `reduce15` (proved bit-exact), the 3-share inversion chain, and the column-major solver, for which Lean proves completeness as well as soundness: the flag is set exactly when the system has full column rank and is consistent. The decapsulation composition theorem runs on the two column-major solves. Differential tests compare every function with `bivine-kem`, including an end-to-end decapsulation assembled from the Lean models. |
| SPEC, paper, analysis | | SPEC v3.1 with the field, `SampleFp`, the Freivalds bound at 1/256 and new vectors. `differential_test.py` is rewritten as an independent GF(2⁸) reference (shift-and-add multiply, RREF) and agrees bit for bit with the Rust KAT, including the rejection key. `security_estimator.py` and `param_search.py` run at q = 256 and give the same parameter sets; the DFRs are 2⁻²⁰⁸·⁰, 2⁻²⁷²·⁰ and 2⁻³³⁶·⁰, with the same design margins of about +10 bits. |

### 9.2 What the audits found during the port

- **A hardware divide in the solver (aarch64).** `chunks_exact_mut` over a runtime width compiled to `udiv`; the loop is now indexed.
- **LLVM turning masks back into multiplies.** The byte broadcast `p * 0x0101…` and the mask `(m << 8) − m` were folded into `umull` on Cortex-M3 and `__mulsi3` on RV32I. Both now go through `opaque` barriers; `audit_asm.py` passes on thumbv7m.
- **Analyzer false positives.** Three-operand `imul` treated as read-modify-write, fall-through after `panic_bounds_check` and `slice_index_fail`, `cbz`/`cbnz` overflow checks, and IT blocks on public flags. Each fix in `ct_audit.py` keeps the negative self-tests passing.
- **Fault injection.** `binary_fi_audit.py` gives 0 critical outcomes in 8,486 single-instruction skips across the masked, core and bare-metal campaigns after all fixes.

### 9.3 Adversarial review

Three reviewers were given the code without these conclusions.

- **Correctness and faults.** No bugs. Edge parameters (K = 1, K = v, K = 254, odd n), ciphertexts of every rank, and all four decaps paths agree; a whole-instruction NOP campaign on the core gave 0 critical outcomes in 3,573 trials.
- **Constant time.** Three regressions of the port, all fixed and verified: the scalar multiply called the variable-time `__mulsi3` on RISC-V without M; secret `MulTab`s were left in dead stack on x86 (a stack probe found one after decaps, none after the fix); debug Cortex-M3 builds used `umull` for overflow checks (now `wrapping_mul`).
- **Masking.** The new arithmetic (inversion chain, refreshes, bit-slicing, sponge-output shares) is sound: the refresh and ISW multiply are exhaustively 2-SNI, and a GF(16) analog of the inversion chain shows no leaking wire pair. Two breaks predate the port; both are fixed:
  - *All three shares in one register.* Gadgets taking `[Fp; 3]` by value were called out of line, and the ABI passed the triple in one register as s0 | s1 ≪ 8 | s2 ≪ 16, so one register probe gave the secret (about 60 call sites, including the lifted kernel vectors, `r_hat` and `E_hat`). The gadgets are now `#[inline(always)]`, and two closures take the shares as separate arguments. The aarch64 release build has no packing site left (40 before), and the M3 build has no gadget call. `audit_asm.py` now fails on any out-of-line call to such a gadget; the check fires on the old assembly.
  - *A second-order leak of fo_ok in `zero_and_poison3`.* The OR/AND fold combined each word with its own shifted copy without a refresh, so two ISW partial products held all three shares of one lane bit. The reviewer's two-probe attack recovered fo_ok in 2,000 of 2,000 traces per class; with the shifted copy refreshed it is at chance.
  - Also corrected: the Freivalds fault-escape bound (about 2⁻²⁸ for 4 rounds, not 2⁻³²) and SPEC's claim that `solve_ok` stays masked (its rank part is public).

### 9.4 Masking and constant-time fixes after the review

The items the three reviews left open, all but two of which predate the port, were fixed in a second round:

- **Tests that can detect broken masking.** The gadgets record their own wires under `#[cfg(test)]` (the release assembly is unchanged), and the tests check that no wire, and no pair of wires of the inversion chain (189 wires) or of a zero-check fold step, depends on the secret. They use fixed-versus-fixed classes, deterministic seeds and chi-square bounds at a family-wise false-alarm rate of 10⁻⁶, with positive controls. The three known breaks each fail them: the inversion in the clear (1,305 times the bound), the ISW multiply without the refresh of its second operand (3.6 times), and the fold without the refresh of its shifted copy (3,600 times). The real code stays below 0.95 of the bound across five seeds. The four tests take about 1 s.
- **The shuffle.** Fisher–Yates swapped at a secret index and drew its bound with a `u128` multiply (`UMULL`/`UMLAL` on Cortex-M3). The permutation now comes from a bitonic sorting network over random keys, with constant-time comparisons and masked swaps, and its swap decisions are replayed to move per-index data. On the streaming path no address depends on the order: the solver's columns, `r_hat` and the public R blocks are kept in processing order, `r_hat` returns to natural order through the reversed network before the FO check, and the index only enters SHAKE. The share-MAC row order uses the same mechanism.
- **The MAC-key rank** in `MaskedSecretKey::from_bytes` is checked with the constant-time solver (`ct_full_row_rank`) instead of `Matrix::rank`.
- **DIT.** `ct::DitGuard` sets `PSTATE.DIT` for keygen, encapsulation, decapsulation, the masked loaders and decapsulation, the bare-metal API, the AEAD and HPKE, and in every worker thread, and restores it afterwards. It is enabled at compile time on Apple targets and by run-time detection elsewhere.
- **Poly1305 on RISC-V without M.** The 16×16 products are masked shift-and-add; the 100 `__mulsi3` calls on key limbs are gone (riscv64 without M takes the same path).
- **Share transitions introduced by the port.** `bitslice_shares3_x64` and `shares_to_bytes3` refresh one share array at a time, so no paired store joins two raw shares of a plane and no consecutive stores hold the shares of one element.
- **Audit coverage on Cortex-M3.** The build with `alloc` (KEM, HPKE, masked decapsulation) now gets the multiply/divide check and rules A–E too: no `UMLAL`, 63 `UMULL`s that are all overflow checks, and 0 rule findings after removing a `Vec::drain` and two `array::from_fn` closures whose pointer compares the analyzer could not prove public.

After these changes: all tests, both KAT verifications, the inlean equivalence tests and the four assembly audits pass, and `binary_fi_audit.py` gives 0 critical outcomes in 8,704 skips. Interleaved against the commit before the fixes, masked decapsulation is 3–7% slower (the network and the oblivious moves); the other operations are unchanged within noise.

### 9.5 Transitions, pre-expanded keys and x86

Three items from the open list of the previous round:

- **Transitions between shares.** With 3 shares, a leakage sample that depends on two values (a register overwritten, two words in a row on the bus, a memory cell replaced) can combine two shares, and a second-order attack then needs only the third. Which shares meet in a register is decided by the compiler. All masked code (`MaskedSecretKeyN<D>`, the gadgets, masked SHAKE, the masked RREF, the solver's right-hand side and Pass 2) is now generic in the share count `D`, with ISW gadgets of `D (D - 1) / 2` pair masks. `MaskedSecretKey` (`D = 3`) is unchanged: the same keys, outputs, mask order and wire-level tests (checked against the previous commit at Toy and L1: serialized keys, refreshed keys, shared secrets and rejection keys are identical). `MaskedSecretKey5` (`D = 5`) is second order also under transitions: two samples that each combine two values see at most four of the five shares (`D >= 2t + 1`, Balasch et al., CARDIS 2014). Its domain-separated mask streams absorb `D`, its serialization is longer, and a loader for one share count rejects keys of the other.
- **Measuring it.** `scripts/leakage_sim.py` builds the gadgets for `thumbv7m-none-eabi` (`bench/leakage_sim/harness`, entry points in `masked::leakage_harness` behind the `leakage-harness` feature, which replaces the mask RNG with simulator-written bytes and refuses to build with `std`). It emulates them with Unicorn, models every cycle as the Hamming distances of the ALU operand buses, of the written register (old and new value, plus the new weight), and of the memory bus and memory cell, and runs fixed-versus-fixed Welch tests at first order and at second order, univariate and bivariate over all sample pairs (Bonferroni, family-wise false-alarm rate 10⁻³). At 2¹⁴ traces per class:

  | Gadget | 1st order, 3 / 5 shares | 2nd order bivariate, 3 shares | 2nd order bivariate, 5 shares (threshold) |
  |---|---|---:|---:|
  | `refresh_fp` | ok / ok | 90.4 | 4.7 (5.8) |
  | `mul_fp` | ok / ok | 127.8 | 5.0 (6.3) |
  | `inv_nz` | ok / ok | 128.4 | 5.6 (6.8) |
  | `share_bit` | ok / ok | 177.8 | 4.7 (5.8) |
  | `refresh_u64` | ok / ok | 61.4 | 4.5 (5.9) |
  | `and_u64` | ok / ok | 101.6 | 4.6 (6.1) |
  | `or_u64` | ok / ok | 93.5 | 4.7 (6.1) |
  | `mux_u64` | ok / ok | 130.0 | 5.3 (6.1) |
  | `mux_bytes` | ok / ok | 137.8 | 4.8 (6.3) |
  | `bitslice` (8 elements) | ok / ok | 28.8 | 5.0 (6.6) |
  | `shares_to_bytes` (8) | ok / ok | 87.8 | 4.7 (6.3) |
  | `dot` (length 8) | ok / ok | 112.1 | 5.4 (6.6) |
  | `proj_vec` (2 × 4) | ok / ok | 115.3 | 5.5 (6.8) |
  | `zero_check` (4 bytes, 2¹² traces) | ok / ok | 11,723.4 | 5.9 (7.2) |

  The 3-share thresholds are 5.7 to 6.9. The zero check runs on 2¹² traces per class, as its all-pairs test over 23,000 to 66,000 varying samples would otherwise take too much memory and time. Its 3-share figure is extreme because the model has no noise: two one-bit samples near the end, one share of the result bit and a `pop` that combines the other two, are perfectly anti-correlated when the difference is zero and perfectly correlated otherwise. The worst samples of the other 3-share gadgets are the expected ones: two shares loaded back to back, a share stored over another, `strd`/`ldrd` of two share words, and LLVM keeping two shares of a `[Fp; 3]` in one register (`orr r0, r1, r2, lsl #8`). Two positive controls are caught: one unmasks the value (first order), the other only loads share 1 into the register that held share 0 (bivariate |t| about 91). The emulator had two bugs on the way. Unicorn reuses blocks translated while no hook was attached, so hooks added per call skipped the instructions of code that had already run, until a cache flush made a gadget look data-dependent; the code hook is now attached once, before any code runs. And with a memory hook attached, Unicorn 2.1 mistranslates IT blocks that contain a conditional load or store: `zero_check/5` stopped on a valid `bne.w` after `ittt eq; ldreq; streq; cmpeq`, and such code could as well run wrongly without stopping. Compared with decoded accesses, the memory hooks also never reported the loads of `pop` and `ldm` and missed some single loads, so the first results lacked those samples. The simulator therefore no longer uses memory hooks. It decodes every access from the instruction (Capstone operands, register values, IT conditions from the flags). On the first trace of every chunk it checks each decoded access against what the instruction did: the loaded register must hold the decoded word, and the stored cell the decoded value. And it replays every trace on a second emulator without hooks, whose outputs must match. The results above are from this version.
- **Audit coverage of the generic code.** Generic functions are compiled only where they are used, and the library itself uses only 3 shares (in HPKE); the static `masked::SHARE_COUNT_INSTANCES` puts the 5-share decapsulation, loader, sharing and refresh into the library build, and `audit_asm.py` fails unless both instantiations are present. Auditing them found two regressions of the generic rewrite, both fixed: `core::array::from_fn` and `<[T; N]>::map` were not always inlined, so `[Fp; 3]` crossed an out-of-line call packed into one register (the share-triple check fired on `isw_pow2k`, `isw_dot_ref` and `sec_mux_bytes`; all share arrays now come from an `#[inline(always)]` builder), and a predicated load on the test-only `dsh_abort` hook in the 5-share Cortex-M3 code (now branch-free). The demangler of `ct_audit.py` also read const-generic arguments as identifiers and now skips them.
- **The pre-expanded masked path** no longer reads the expanded matrices: masked decapsulation regenerates them from the seed in processing order for an `ExpandedMaskedSecretKey` too, which costs no measurable time next to the masked arithmetic.
- **x86.** `ct::DitGuard` uses Intel's user-mode DOITM (`RDDOITM`/`SETDOITM`/`WRDOITM`, enumerated by `CPUID.(7,1):ECX[10]`) where the processor has it, and checks that the bit was set, since the instructions are NOPs unless the operating system enables them. `audit_asm.py` checks the x86 assembly against Intel's DOIT instruction list (rule G; floating-point-domain bit moves count as their listed integer twins) and for data-dependent shift counts (rule F). The AVX2 Keccak loads its lanes through an aligned structure, and the multiplier-table builders take the lowest set bit of their public loop counter from a 16-entry table instead of `trailing_zeros` (TZCNT/BSF are not on the DOIT list).

**Still open.**

- **Transitions with 3 shares** remain a second-order leak by construction (Section 9.5); use `MaskedSecretKey5` where that matters. The simulator models one in-order core without glitches, the gadgets in isolation and with reduced sizes (8-element bit-slicing, a 4-byte zero check), and it is not a measurement of a device. Glitches can combine more than two values, which 5 shares only partly covers.
- **The leakage tests see only recorded wires.** Code that recombines shares outside the probed gadgets would not be seen, although structure checks (gadget counts per chain and per fold) would notice a rewrite.
- **x86 data-independent timing** depends on the operating system enabling user-mode DOITM; processors with only the older DOITM need the kernel to set it, and the guard does nothing there.
- **The binary fault-injection campaign** runs on the 3-share build only; the 5-share code is the same source with the same checks, covered by the source-level fault tests.
- **Audit coverage.** `audit_asm.py` has no RISC-V mode (the RISC-V checks above were done by hand on `riscv32i` assembly), misses indices that arrive at full width, and counts other branches on data without enforcing them.
- **Cortex-M3 speed** is still a static estimate.

### 9.6 Performance (measured)

`bench/compare.py --baseline 50939a7 --runs 4` on the M5 Pro, interleaving the last F₂₅₁ commit with the GF(2⁸) code, default features (best of four, milliseconds):

| Set | KeyGen | Encaps | Decaps | Masked decaps | Bare-metal decaps |
|---|---:|---:|---:|---:|---:|
| `BiVine-KEM-128` | 2.65 → 1.80 | 1.36 → 0.91 | 3.89 → 1.90 | 90.0 → 33.1 | 10.5 → 6.13 |
| `BiVine-KEM-192` | 7.31 → 4.84 | 3.54 → 2.23 | 9.62 → 4.58 | 217.7 → 76.7 | 32.1 → 18.7 |
| `BiVine-KEM-256` | 15.5 → 10.2 | 7.18 → 4.78 | 18.5 → 8.90 | 437.9 → 149.7 | 74.9 → 43.8 |

These figures predate the fixes of Section 9.4, which made masked decapsulation 3–7% slower (60–63% faster than F₂₅₁ in total). The generic share count of Section 9.5 costs the 3-share code about 2% more (`--baseline 4767c8b`: 34.4 → 35.0 ms at L1, 80.1 → 81.8 at L3, 157.9 → 161.1 at L5; it was 4% until the refresh order became a closed-form range that unrolls). With 5 shares, masked decapsulation takes 95.0, 221.1 and 436.7 ms (2.7 times the 3-share time, near the ratio 25/9 of the share products). Decaps is 51–52% faster, masked decaps 63–66% (2.7–2.9×, against the estimate of about 1.7× in Section 4; the estimate did not count faster field arithmetic in the masked RREF, which probably explains the difference, argued), encaps 33–37% and keygen 32–34%. The load average was 4 to 17, so differences of a few percent are noise.

Keygen needed one fix after the port. It built and wiped a multiplier table for every scalar of S_Lᵀ L + Q when multiplying by S_R (K·o·v tables, 546k at L1, each used on one row of o bytes), and on the x86 CI runner GF(2⁸) keygen came out slower than F₂₅₁. S_R is the same for every form, so its tables are now built once, as for S_L. `BiVine-Toy` keygen is still about twice as slow as over F₂₅₁ (0.06 → 0.13 ms): its rows (o = 10) are shorter than one vector and take the scalar path. The bare-metal keygen and the trapdoor check of the masked key loader (`verify_trapdoor_consistency_unmasked`) still build one table per scalar; neither is benchmarked.

On x86 the CI benchmark ([run 52660576252](https://github.com/DrWhax/bivine-kem/actions/runs/52660576252), Intel Xeon 6973P-C, AVX2 and GFNI) gives L1 keygen 5.76 ms, encaps 1.93 ms, decaps 3.97 ms and masked decaps 67.9 ms. The last F₂₅₁ run landed on a different CPU (AMD EPYC 9V45), so these are not an A/B; the controlled x86 comparison is Section 4.5 of [condition4.md](../bench/f256_kernels/condition4.md).
