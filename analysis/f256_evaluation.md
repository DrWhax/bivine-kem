# F₂₅₆ instead of F₂₅₁ for BiVine-KEM: evaluation

**Question.** Should BiVine-KEM move from the prime field F₂₅₁ to the binary field F₂₅₆ = GF(2⁸)? The claim to check: the paper's reason for odd q does not apply to bipartite forms. If so, F₂₅₆ gives the same security at the same size, and it removes rejection sampling, the sampling bias, strict decoding and the mod-251 masking conversions.

**Answer.** Mostly yes. Switch, but only under the conditions in Section 7. Each claim below is labelled **measured** (a script or benchmark was run) or **argued** (reasoning only).

| | F₂₅₁ (today) | F₂₅₆ = F₂[x]/(x⁸+x⁴+x³+x+1) |
|---|---|---|
| Estimated security, sizes, parameters | — | Identical (measured: the Support Minors costs do not depend on q) |
| Structural rank behaviour, Support Minors b = 1, 2 | Generic | Generic, in 42 of 42 toy instances (measured) |
| Σ rᵢMᵢ kernel (NEON, 1 thread) | 1× | 2.3–3.8× faster (measured) |
| Streaming encaps / decaps (1 thread) | 1× | About 2× faster as the code stands; about 1.3× against a vectorized F₂₅₁ sampler (estimated from a profile) |
| Masked decaps | 1× | About 2× faster (estimated from a profile). The A2B/B2A gadgets and Lean Theorems 77 and 78 go away. |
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
| old L1 (62,186,124,38) | 251 | 137.73 | 134.35 | **132.76** | 322.4 / 170.9 | 515.3 / 268.2 | 223.1 | 2⁻³⁹⁸·⁶ | 476,689 / 34,596 |
| | 256 | 137.73 | 134.35 | **132.76** | 323.5 / 171.5 | 517.1 / 269.1 | 223.1 | 2⁻⁴⁰⁰·⁰ | same |

¹ At L3 and L5, n − K = o, and the KKM variant of the row annihilator does not apply. The quantum Support Minors version costs 380 bits at L3 and 517 bits at L5.

- `double_kkm_support_minors_cost` and the KKM part of `row_annihilator_cost` take q as an argument but never use it. The floor is therefore independent of q **by construction**. The attacks that guess field elements (kernel, Kipnis–Shamir, hybrid Support Minors) scale with log₂q and gain only 0.29% (8 / 7.97).
- The DFR bound (q/(q−1))²·q^(−2(o−r_E+1)) improves by 0.74 / 1.0 / 1.2 bits at L1 / L3 / L5. The gap o − r_E = 12 / 16 / 20 does not change: one less would miss the DFR ≤ 2^−(λ+64) rule by 0.01 bits with F₂₅₆ (0.7–1.2 bits with F₂₅₁).
- **Result.** Both fields give the same parameter sets, the same sizes and the same design-rule margins. The estimator cannot tell the two fields apart. The real question is whether the "generic" (Bardet–Gilard) rank behaviour also holds in characteristic 2. Section 2 tests that.
- *Note.* `ParamSet.bytes_per_elem` returned 2 for q = 256 at HEAD. The working tree already fixes this: it now uses `(q-1).bit_length()`.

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

- *Setup.* A HEAD snapshot of the old L1 set, run on 1 thread without `parallel` and sampled with macOS `sample`.
- *Single-thread times.* Encaps (streaming) 7.6 ms, decaps 21.8 ms, masked decaps 294 ms.
- *Encaps.* The scalar rejection loop takes **45%** of streaming encaps. SHAKE128 takes 31%, `pk_hash` 10%, U/V sampling 3% and Σ rᵢMᵢ only **5%**.
- *Decaps.* Rejection takes 37%, SHAKE128 24%, `ct_solve_unique` 14% and building the systems 10%.
- *Correction to the premise.* Encaps is dominated by Σ rᵢMᵢ only with a pre-expanded key. Streaming encaps is dominated by public-matrix expansion.

**End-to-end impact (estimated).** These figures combine the profile fractions with the kernel speed-ups above.

- *Streaming, old L1.* Encaps drops from 7.6 to about 3.7 ms and decaps from 21.8 to about 12 ms, both about 2×.
- *Where the streaming gain comes from.* Most of it is the removed rejection loop. A vectorized F₂₅₁ rejection sampler, which has not been written (TBL compaction at about 0.15 ns per byte, assumed), would bring F₂₅₁ to about 4.8 ms and 15 ms. F₂₅₆ would then be ahead by only about 1.3× and 1.25×.
- *Pre-expanded encaps, new L1.* About 0.48 ms drops to about 0.20 ms (about 2.4×).
- *Pre-expanded decaps.* About 1.2–1.3× faster.

**x86 (argued).**

- *Current F₂₅₁ AVX2 kernel.* `axpy_u32` widens to u32 and uses `vpmulld`: 8 lanes per iteration and 2 µops at about 10 cycles latency.
- *GFNI.* `vgf2p8mulb` does 32 (VEX) or 64 (EVEX) products per instruction with 0x11B built in. This makes both axpy and variable × variable products about 4–8× cheaper. GFNI is available on Intel Ice Lake and later, on Alder Lake (should apply to the i5-12400T in the README, not verified), and on AMD Zen 4 and later.
- *Without GFNI* (Skylake to Comet Lake, Zen 1–3).
  - `vpshufb` nibble tables handle scalar × vector products at about 2× the current speed.
  - Variable × variable products (Y = O_LᵀCO_R, Mᵢxⱼ, UVᵀ) have no cheap instruction. They need restructuring into scalar × vector form, or bit-slicing.
- **Cortex-M3/M4 (bare metal)** has no carry-less multiply. A GF(2⁸) multiply costs about 30 cycles in constant-time shift-and-XOR form, compared with a 1-cycle `MUL` plus `fold16` today. Options: bit-slicing, or per-coefficient tables indexed only by public bytes, which is constant time on cacheless cores. Unmasked bare-metal speed could regress, so measure before committing.
- Every path must avoid log/exp tables, because they are secret-indexed loads.

## 4. Masking (measured profile, argued design)

**Shares.** With q = 2⁸, additive shares are XOR shares. The output bytes of the masked SHAKE are therefore valid field shares, and field shares can be absorbed directly.

**Where masked decaps spends its time today (old L1).**

- *U′/V′ derivation.* `squeeze_fp_secret_masked3` takes **33%**. Of this, B2A (`b2a_u64_mod251_3share`) is 19% and masked Keccak squeezing 13%, because each element costs 8 masked bytes.
- *Masked RREF.* 32%, of which mask randomness is about 21% of the total.
- *Zero check.* The A2B zero check takes 4%.
- *Mask randomness.* `MaskRng` randomness takes 57% inclusive. `next_fp` draws 8 bytes per F₂₅₁ mask; an F₂₅₆ mask is 1 byte.
- *Estimate.* With these removed or reduced, masked decaps takes about 45–50% of today's time (about 2×).

| Component | With F₂₅₆ |
|---|---|
| `sec_add_mod251_x64_3share` (9-bit adder, `+5`, mux; 30 `sec_and3` per 64 lanes) | **Removed** |
| `a2b_fp251_x64_planes3`, `a2b_fp251_slice3`, `a2b_fp251_bit3` (r̂ → hash, kernel flags) | **Removed**: shares are already Boolean; only a share-wise bit transpose remains |
| `a2b_fp251_zero_and_poison3` | **Simplified** to two OR/AND trees over bit planes, keeping the lane counters, re-sharing and keyed poison. About 24 instead of 144 `sec_and3` per 64 lanes. |
| `b2a_u64_mod251_3share`, `sec_add3_u64_carry` (Kogge–Stone), `one_bit_b2a_3share_fp` | **Removed**. 24,960 conversions per masked decaps at the new L1 |
| `MaskedShake256::squeeze_fp_secret_masked3` | **Simplified** to a plain masked squeeze of 1 byte per element: about 184 masked Keccak-f calls instead of about 1,470 at the new L1 |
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

Sizes are those at HEAD. The working tree is also adding `decaps_core.rs` and `ct.rs`, and those files would change too.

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
| `scripts/audit_asm.py` | New rule: no secret-indexed loads (no log/exp tables) | Small |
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

1. **Constant-time multiplication on every path.** Use TBL, PSHUFB, PMULL, GFNI or bit-slicing, never log/exp tables, and enforce this in `audit_asm.py`.
2. **Re-run the structural cryptanalysis over F₂₅₆** after adding a field abstraction to `analysis/`: Support Minors ranks at b = 1–3 (ADV-1), the decision distinguishers, the Kipnis–Shamir break at r = 2, and the multi-ciphertext compound attack. The toy check here covers only Support Minors at b ≤ 2. It found no deviation at q ≥ 4, but it is not a substitute.
3. **Accept the Lean work.** Building a GF(2⁸) `CommRing` without Mathlib is real effort. Schedule it before Lean and inlean grow further.
4. **Measure the platforms without carry-less multiply** (x86 without GFNI, Cortex-M3/M4) before promising speed-ups there.

**Why switch.**

- Security is neutral by every estimate and experiment.
- Sizes and parameters are identical.
- NEON (measured) and GFNI x86 (argued) are faster.
- Masked decaps is about 2× faster, and the A2B/B2A layer goes away entirely.

**Fallback.** If conditions 3 or 4 cannot be met now, stay on F₂₅₁ and vectorize the public rejection sampler. That alone recovers most of the streaming encaps and decaps speed-up, because the scalar loop is 37–45% of single-thread time. It does not recover the masking simplifications.
