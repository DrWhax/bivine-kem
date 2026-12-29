# Condition 4 of the F₂₅₆ evaluation: platforms without carry-less multiply

[analysis/f256_evaluation.md](../../analysis/f256_evaluation.md), Section 7, condition 4:

> Measure the platforms without carry-less multiply (x86 without GFNI, Cortex-M3/M4) before promising speed-ups there.

This note covers Cortex-M3 (static estimate) and x86_64 (measured on a GitHub Actions runner, Section 4.3; fixed and restructured since, Section 4.4, measured on an Intel i5-12400T, Section 4.5). Section 5 is a design note for condition 1 (no secret-indexed table loads), as enforced in `scripts/audit_asm.py`.

Every figure is labelled with how it was obtained:

- **static estimate**: instruction counts from the compiled listing, multiplied by the timings in the Cortex-M3 TRM. No hardware was run.
- **measured**: a benchmark was run on real hardware.
- **argued**: reasoning only.

## 1. Provisional verdict

| Platform | Field kernels alone | End to end (unmasked) | Condition 4 |
|---|---|---|---|
| Cortex-M3 (static estimate) | GF(2⁸) is slower on single multiplication (2.4–2.7×), variable × variable dot products (1.7–2.2×) and scalar × vector axpy (1.35–1.55×). It is faster on Gauss–Jordan row elimination (1.6–1.9×). | Streaming encapsulation at L1 takes about 0.88× the F₂₅₁ cycles. Keccak dominates on M3. Dropping the rejection loop and the 8-byte secret sampling outweighs the slower axpy. | **Provisionally met as "no regression", not as a speed-up.** Promise "about the same, up to ~10% faster" on M3, not the 2–3× of NEON. Confirm with DWT cycle counts on hardware before stating it in the paper. Variable × variable products must be written in axpy or bit-sliced form, never as per-element `gf256::mul`. Masked decapsulation is not covered here. |
| x86_64 without GFNI (measured, AMD EPYC 9V45 with GFNI hidden) | Σ rᵢMᵢ 7.0–9.2× faster than F₂₅₁ AVX2 (1.4–2.4× with tables rebuilt per row). Gauss–Jordan 0.48–0.70× (slower). Variable × variable dot products 5.8–7.4× slower (AVX2 shift-xor against `vpmaddwd`). | Not run end to end. Encapsulation would gain (Σ rᵢMᵢ and the removed rejection loop); decapsulation's Gauss–Jordan and every variable × variable product would lose unless restructured. | **Not met on that run; re-measurement pending.** Two benchmark bugs found since, a new Gauss–Jordan and no variable × variable products in decaps (Section 4.4). |
| x86_64 without GFNI (measured, Intel i5-12400T, PSHUFB backend, after the fixes) | Σ rᵢMᵢ 4.5–6.1× faster. Column-major constant-time Gauss–Jordan 2.15–2.29× faster than the same algorithm over F₂₅₁ (old per-row-table design 0.76–1.00×). Variable × variable dot products 4.3–5.6× slower, no longer used by decaps. | Encaps 1.20–1.31×, decaps 1.69–2.02× faster than F₂₅₁ with a vectorized sampler (e2e skeleton within 1% of the real KEM). | **Met.** Section 4.5. |
| x86_64 with GFNI (measured: AMD EPYC 9V45, then Intel i5-12400T) | axpy and dot faster than PSHUFB on both. The slow GFNI Gauss–Jordan of the first run was the `memcpy` tail; on the i5 the column-major solve is 2.60–2.92× faster than F₂₅₁, and end to end decaps is 1.86–2.24× faster than F₂₅₁ with a vectorized sampler. | Encaps 1.20–1.33×, decaps 1.86–2.24× (e2e skeleton) | Not part of condition 4 (GFNI is a carry-less multiply). |

## 2. Cortex-M3: static cycle estimate

### 2.1 Method

- **Kernels.** [`cortex_m3/src/lib.rs`](cortex_m3/src/lib.rs) is a `no_std` crate with no dependencies. It contains:
  - F₂₅₁ kernels that copy the 32-bit paths of `crates/bivine-kem/src/field.rs` (`from_u32_fold16`, `csub_u32`, `from_u64`) and the scalar kernels of `simd.rs` (`dot_fp_scalar`, `axpy_u32_scalar`, `ct_row_elim_scalar`). It also copies the inner loop of `squeeze_fp_public`.
  - GF(2⁸) kernels with no branches and no tables. Every multiply is a 32-bit `MUL`, never `UMULL`.
  - The benchmark's scalar Keccak-f[1600] (`src/keccak.rs`, as in `xof.rs`), included for scale.
- **Self-tests.** `cargo test` in `cortex_m3/` and the self-test of the benchmark binary check every kernel against a scalar reference. Both products are checked exhaustively: 65,536 pairs for GF(2⁸) and 251² for F₂₅₁.
- **Estimator.** [`cm3_cycles.py`](cm3_cycles.py) does the following:
  1. Builds with `cargo rustc --release --target thumbv7m-none-eabi -- --emit=asm`.
  2. Finds each kernel's hot loop: the innermost loop with the most data loads.
  3. Derives elements per iteration from the bytes loaded through data pointers (not `sp` or `r7`), so LLVM's unrolling is accounted for.
  4. Applies the instruction timings of the Cortex-M3 TRM (ARM DDI 0337):
     - ALU, shifts, bit-field instructions and `MUL`: 1 cycle; `MLA` and `MLS`: 2.
     - Single `LDR`/`STR`: 2, or 1 when pipelined behind another load or store.
     - `LDM`, `STM`, `PUSH`, `POP`: 1+N; taken branch: 1+P with P = 1–3; untaken branch: 1; `IT`: 0–1.
  5. Fails on `UMULL`/`UMLAL`/`UDIV`/`SDIV` and on nested loops.
- **Ranges.** Every figure is a [best, worst] range over P, load pipelining and IT folding.
- **Not modelled.** Flash wait states (zero-wait-state memory is assumed), bus contention and interrupts.

```sh
python3 bench/f256_kernels/cm3_cycles.py               # full report
python3 bench/f256_kernels/cm3_cycles.py --markdown    # the table below
python3 bench/f256_kernels/cm3_cycles.py --show gf256::axpy_swar   # annotated hot loop
```

### 2.2 GF(2⁸) kernels for Cortex-M3

All GF(2⁸) kernels work in F₂[x]/(x⁸+x⁴+x³+x+1), the AES polynomial 0x11B.

- **`gf256::mul`** computes a carry-less 8×8 product as eight rounds of `r ^= (a << i) & mask_i`.
  - `mask_i` comes from `SBFX` (bit i of b, sign-extended), and the AND uses a shifted operand, so each bit costs three instructions.
  - Two reduction folds follow, `x ^= h·0x11B` with `h = x >> 8`.
- **`gf256::dot_clmul`** does one element per iteration. It XORs the unreduced 15-bit products and reduces once at the end.
- **`gf256::dot_swar16`** puts two 16-bit lanes in each register and handles four elements per pair of words.
  - The even and odd bytes are spread with `AND 0x00FF00FF`.
  - A bit of b expands to a 0xFFFF lane mask with `(m << 16) - m`.
- **`gf256::dot_bitsliced`** does 32 elements per iteration.
  - SWAPMOVE transposes 32 bytes into 8 bit-planes: 12 SWAPMOVEs, 48 instructions per operand.
  - One Karatsuba level splits the product into three 4×4 bit-sliced products (16 AND and 16 XOR each).
  - The three products are accumulated separately across blocks and combined once at the end, which the dot product allows because it is linear. The end also does one reduction and eight parities.
- **`gf256::axpy_swar`** computes `dst ^= c·src` with four bytes per register.
  - Eight constants `c·xⁱ` are computed once per call, each replicated ×4.
  - Per bit: `AND 0x01010101` with a shifted operand, `RSB m, m, m, lsl #8` (which turns the bit into 0x00 or 0xFF), `AND`, `EOR`.
  - This one kernel serves both the Σ rᵢMᵢ loop and row elimination, because subtraction in GF(2⁸) is XOR.

**Optimization barrier.** Without a barrier, LLVM rewrites `r ^= v & mask` into a predicated `LSLS; IT MI; EORMI`, keyed on the secret bit of b. The GF kernels therefore pass every mask through an empty `asm!` barrier, the same construction as `ct::opaque` in `crates/bivine-kem/src/ct.rs`. The barrier emits no instruction, and the predicated instructions disappear (`gf256::mul` now has none).

The F₂₅₁ copies have no barrier, because they must match production code generation. On M3, LLVM compiles their `csub` to `IT LT; MOVLT` (see Section 5, rule D).

### 2.3 Results (static estimate, not a measurement)

Cycles per element, or per call for `mul`. "Amortized" adds the cycles outside the loop divided by n = 156; that outside-loop count is an upper bound.

| Operation | F₂₅₁ kernel | F₂₅₁ | GF(2⁸) kernel | GF(2⁸) | GF / F₂₅₁ |
|---|---|---:|---|---:|---:|
| Single multiplication (cycles per call) | `f251::mul` | 14–16 | `gf256::mul` | 38 | 2.4–2.7× |
| Dot product, variable × variable | `f251::dot` | 7.5–9.0 (amortized 8.4–10.1) | `gf256::dot_bitsliced` | 15.2–16.4 (16.7–17.9) | 1.7–2.2× |
| | | | `gf256::dot_swar16` | 18.2–18.5 (19.9–20.2) | |
| | | | `gf256::dot_clmul` | 32–34 | |
| Scalar × vector, Σ rᵢMᵢ inner loop | `f251::axpy_u32` (lazy u32) | 8.5–9.2 | `gf256::axpy_swar` | 12.4–13.1 (14.9–15.7) | 1.35–1.55× |
| Final reduction of the lazy accumulators, once per sum | `f251::reduce_u32` | 22.8–25.8 | none | 0 | — |
| Gauss–Jordan row elimination | `f251::row_elim` | 20.8–25.0 (21.6–26.0) | `gf256::axpy_swar` | 12.4–13.1 (14.9–15.7) | 0.50–0.63× |
| Public rejection loop, per squeezed byte | `f251::reject_public` | 14–16 | none | 0 | — |
| Keccak-f[1600] (compiled Rust), per permutation | `sponge::permute` | 21,209–23,527, i.e. 126–140 per SHAKE128 byte | same | same | — |

**Instruction mix of each hot loop**, as printed by the script:

- `f251::mul`, per call: 15 instructions (10 ALU, 2 MUL, 1 MLA, 2 IT). LLVM sees that the product is below 2¹⁶, so the three fold16 steps vanish.
- `gf256::mul`, per call: 38 instructions (24 ALU, 14 ALU with shifted operand).
- `f251::dot`, 4 elements per iteration: 24 instructions (10 ALU, 4 MUL, 9 loads, 1 branch).
- `gf256::dot_bitsliced`, 32 elements per iteration: 360 instructions (160 ALU, 48 ALU+shift, 90 loads, 61 stores, 1 branch). Only 16 of the loads are data. The other loads and all the stores are register spills and the 21 accumulators.
- `f251::axpy_u32`, 4 elements per iteration: 18 instructions (3 ALU, 4 MLA, 6 loads, 4 stores, 1 branch).
- `gf256::axpy_swar`, 16 elements per iteration (LLVM unrolled it 4×): 171 instructions (75 ALU, 60 ALU+shift, 30 loads, 5 stores, 1 branch). 8 of the loads are data; the other 22 are stack reloads of spilled constants and words.
- `f251::row_elim`, 4 elements per iteration: 80 instructions (42 ALU, 8 MUL, 4 MLA, 9 loads, 4 stores, 12 IT, 1 branch).

**What the GF(2⁸) kernels cost in spills.** The GF(2⁸) loops lose a large share to register spills, because Cortex-M3 has 13 usable registers when r7 is the frame pointer.

- Bit-sliced dot product, written by hand: counting instructions gives a lower bound of about 8–10 cycles per element. Per 32 elements:
  - 96 transposition instructions;
  - 104 Karatsuba instructions;
  - 42 accumulator loads and stores;
  - 16 data loads.

  That only matches F₂₅₁'s 7.5–9.0.
- SWAR axpy, written by hand: about 10 cycles per element, because the eight constants do not all fit in registers.

So the ranking does not change with hand-written assembly: on M3, GF(2⁸) is slower for products and faster for row elimination.

### 2.4 What this means end to end (derived from the rows above, not run)

On Cortex-M3 the public matrices must be streamed, because 64–128 KB of SRAM cannot hold an expanded key. The streaming loop for one public element costs:

| Per public matrix element | F₂₅₁ | GF(2⁸) |
|---|---:|---:|
| SHAKE128 bytes (126–140 cycles/B; F₂₅₁ needs 256/251 times as many bytes) | 128–143 | 126–140 |
| Rejection loop | 14–16 | 0 |
| One axpy step | 8.5–9.2 | 12.4–13.1 |
| **Total** | **152–168** | **139–153 (0.91–0.92×)** |

**Streaming encapsulation at L1**, counting only the dominant terms:

- Keccak for public expansion and secret sampling: 14,006 permutations for F₂₅₁ against 13,098 for GF(2⁸). F₂₅₁ squeezes 8 bytes per secret element and GF(2⁸) 1 byte, giving 741 against 93 SHAKE256 permutations.
- The rejection loop.
- Σ rᵢMᵢ over K·n² = 2.46 M elements.
- The final reduction.

The totals are:

| | F₂₅₁ | GF(2⁸) | Ratio |
|---|---:|---:|---:|
| Million cycles | 350–389 | 308–340 | about 0.88 |

That is about 4.9–5.4 s against 4.3–4.7 s at 72 MHz. Keccak is 85–90% of the total, so the field kernels decide little.

**Terms left out.** They add a few million cycles, out of more than 300 million, against GF(2⁸):

- the variable × variable products (UVᵀ in encapsulation; Y = O_LᵀCO_R and the solve in decapsulation);
- pk_hash, which is the same in both fields.

**Decapsulation** re-encrypts with the same streaming loop. It adds Gauss–Jordan, where GF(2⁸) is faster, and the Y products, where it is slower. The ratio should stay about 0.9.

**Caveats:**

- A faster Keccak (for example the XKCP ARMv7-M assembly) makes the sampling loop and the field kernels matter more. The F₂₅₁ rejection loop (14–16 cycles per byte) costs more than the GF(2⁸) axpy penalty (about 4 cycles per element), so the ratio moves further below 0.88: about 0.84 if Keccak were twice as fast. If the F₂₅₁ rejection loop were also rewritten (to about 7 cycles per byte, branch-free compaction), it would be about 0.91. In no case is it a regression.
- Masked decapsulation on M3 is not covered. ISW multiplications cost d² field multiplications, each 38 cycles against 14–16 for F₂₅₁. The A2B/B2A conversions disappear, which is the other side of the ledger.

### 2.5 Cortex-M4

Cortex-M4 is not estimated here. It has single-cycle, data-independent `UMULL`/`UMLAL` and the DSP SIMD instructions (`SMLAD`, `UADD8`), which help F₂₅₁ more than GF(2⁸). Its timings for the other instructions used here are close to M3's, so the M3 kernel ratios are probably optimistic for GF(2⁸) on M4. Measure before claiming anything there.

## 3. x86_64: kernel design

The kernels are in [`src/x86.rs`](src/x86.rs), and `cargo run --release` on x86_64 builds and runs them. The aarch64 path in [`src/aarch64.rs`](src/aarch64.rs) is the previous `main.rs`, unchanged. Its output is the same, preceded by one extra self-test line for the portable kernels.

**F₂₅₁** (copies of `simd.rs`):

| Kernel | Portable path | AVX2 path |
|---|---|---|
| `axpy_u32` | scalar | `_mm256_mullo_epi32` |
| `row_elim` | scalar | u16 Barrett, 16 lanes |
| `dot` | scalar | `vpmaddwd` |

The u32 reduction is scalar, as in `kem.rs`. The portable paths are what x86 without AVX2 runs; LLVM may auto-vectorize them to SSE2.

The path label of the AVX2 `axpy_u32` row says "(simd.rs; LLVM: vpmaddwd)" because LLVM compiles `_mm256_mullo_epi32` on zero-extended bytes to `vpmaddwd` (1 µop). The operands are below 2¹⁶, and the disassembly confirms it. The "x86 (argued)" paragraph of the evaluation ("`vpmulld`, 2 µops at about 10 cycles latency") therefore understates the F₂₅₁ baseline that GF(2⁸) has to beat.

**GF(2⁸), without GFNI:**

- **PSHUFB split-nibble axpy.** It comes in SSSE3 (16 B) and AVX2 (32 B, unrolled to 64 B) versions. The vector tail uses zero padding.
  - Each coefficient gets two 16-entry tables, `lo[k] = c·k` and `hi[k] = c·(k << 4)`. They are built in registers from c·xⁱ (branch-free `xtime`), using `cmpeq`/`and`/`xor` against the index vector 0..15. No memory access depends on c.
  - The product is `pshufb(lo, s & 0x0F) ^ pshufb(hi, (s >> 4) & 0x0F)`. The table index is a register shuffle operand, not an address.
  - Cost per 32 elements: 2 `vpshufb`, 2 `vpand`, 1 `vpsrlw`, 2 `vpxor`, plus two loads and a store.
- **AVX2 shift-and-xor, for variable × variable products.**
  - It runs 8 MSB-first Horner steps per byte: `p = x·p ^ (a & sign(b))` and `b += b`.
  - `x·p` is computed as `(p + p) ^ (0x1B & cmpgt(0, p))`.
  - That is about 64 µops per 32 elements, roughly 2 µops per element, against about 0.25 for the F₂₅₁ `vpmaddwd` dot product (4 µops per 16 elements). There is no fast instruction for this without GFNI.
  - **Consequence for the implementation.** On such CPUs, every variable × variable product must be restructured into scalar × vector form. M·x becomes Σⱼ xⱼ·column j; UVᵀ becomes a sum of outer products.
- **PCLMULQDQ** is on every x86-64 since Westmere. It multiplies one 64×64 pair, so it gives at most four byte products per instruction (in 16-bit-spaced lanes), which cannot compete with PSHUFB. It is not implemented.
- **The portable Cortex-M3 kernels** (SWAR axpy, bit-sliced dot) are also timed on x86, for reference.

**GF(2⁸), with GFNI:**

- `vgf2p8mulb` (VEX, 32 B) for both axpy and dot.
- It runs only when `is_x86_feature_detected!("gfni")` and AVX2 both hold.
- `F256_NO_GFNI=1` hides GFNI, to exercise the dispatch a CPU without GFNI would take.

**Inlining.** Every SIMD kernel is `#[inline(always)] #[target_feature(...)]`. The drivers are compiled with the same features: the hot-cache closures, the Σ rᵢMᵢ loops and the Gauss–Jordan loops. So every SIMD kernel is inlined into its driver, F₂₅₁ and GF(2⁸) alike; the disassembly shows no call to a SIMD kernel inside a timed loop. The exception is the portable `cortex_m3` kernels: they are `#[inline(never)]` so that `cm3_cycles.py` can find them, and their reference rows include one call per kernel invocation.

**Verification before the CI run.** Emulator timings were not used anywhere.

| Path | Where it was checked | How |
|---|---|---|
| SSSE3 and portable | Rosetta 2, `x86_64-apple-darwin` | Rosetta has no AVX2 or GFNI |
| AVX2 (PSHUFB, shift-and-xor, F₂₅₁) | QEMU 11 user mode, `-cpu max` | static `x86_64-unknown-linux-musl` build linked with `rust-lld`; the full benchmark also runs to the end there (33 s) |
| GFNI | Not executed here | QEMU's TCG does not implement GFNI ("TCG doesn't support requested feature ... gfni"). The binary contains 24 `vgf2p8mulb`. |

The self-test checks the following, bit for bit against `gf_mul_ref` and mod 251, before any timing:

- all 65,536 products through each axpy path and each vector multiplier;
- lengths 1–306 and every tail;
- the u16 Barrett worst case for every factor.

On the CI runner, it therefore checks GFNI before GFNI is timed.

## 4. x86 measurements (GitHub Actions)

### 4.1 Command

On an `ubuntu-latest` (x86_64) runner, with Rust stable (tested with 1.101; it needs `as_chunks`, 1.88+, and `#[inline(always)]` on `#[target_feature]` functions):

```sh
cd bench/f256_kernels && cargo run --release
# optional: the dispatch of a CPU without GFNI (same CPU, GFNI hidden)
cd bench/f256_kernels && F256_NO_GFNI=1 cargo run --release
```

As a workflow step:

```yaml
      - name: F256 kernels on x86_64 (condition 4)
        working-directory: bench/f256_kernels
        run: cargo run --release
```

The output starts with the CPU model and a feature line, for example `CPU features: SSSE3 yes, AVX2 yes, GFNI no, ...`, followed by the self-test line listing every verified path. Then come the hot-cache table, Σ rᵢMᵢ, Gauss–Jordan and the sampling costs. A native run should take well under a minute.

**Which CPU the runner has.** GitHub's x86 runners vary: AMD EPYC 7763 (Zen 3, no GFNI), EPYC 9V74 (Zen 4, GFNI) or Intel Xeon 8370C (Ice Lake, GFNI). Read the feature line. On a CPU with GFNI, the PSHUFB rows are still the "without GFNI" figures, but on a newer core than the Skylake to Comet Lake and Zen 1–3 parts that lack GFNI. Say so when reporting.

### 4.2 What the run must show

1. **The self-test passes.** It lists `PSHUFB AVX2` and `AVX2 shift-xor`, plus `GFNI vgf2p8mulb` if the feature line says GFNI yes. Any panic is a failure.
2. **Condition 4, x86 without GFNI.**
   - **Met for the scalar × vector work** if, at L1, L3 and L5:
     - the "speedup PSHUFB AVX2/F251" of Σ rᵢMᵢ is ≥ 1.3×, the cold variant included;
     - the Gauss–Jordan ratio "GF PSHUFB AVX2 (…x)" is ≥ 1.0×.
   - **Not met** if Σ rᵢMᵢ is below 1.0×.
3. **The variable × variable cost**, the ratio "GF dot AVX2 shift-xor" over "F251 dot AVX2 vpmaddwd". It is argued to be 3–8× slower. Record the figure. Condition 4 does not require it to be ≥ 1, but it makes the restructuring of Section 3 mandatory for x86 without GFNI.
4. **With GFNI (if present).** GFNI axpy and dot should beat PSHUFB, and the Σ rᵢMᵢ speedup over F₂₅₁ should be ≥ 2×.

### 4.3 Results

GitHub Actions run [52446377931](https://github.com/DrWhax/bivine-kem/actions/runs/52446377931) (workflow `bench.yml`, 2026-12-29), Rust 1.101.

- **Runner CPU:** AMD EPYC 9V45 96-Core Processor, 4 vCPUs (2 cores × 2 threads) of a shared VM.
- **Feature line:** SSSE3 yes, AVX2 yes, GFNI yes, PCLMULQDQ yes, AVX-512BW yes. The second run hid GFNI (`F256_NO_GFNI=1`); its figures agree with the first run's PSHUFB rows within a few percent.
- **Self-test:** passed on every path: GF axpy (portable SWAR, PSHUFB SSSE3, PSHUFB AVX2, GFNI), GF dot (portable clmul, portable bit-sliced, AVX2 shift-xor, GFNI), F₂₅₁ (scalar, AVX2). This was the first execution of the GFNI kernels anywhere.

| Kernel, ns per element (n = 156 / 228 / 306) | F₂₅₁ AVX2 | GF PSHUFB AVX2 (no GFNI) | GF GFNI | GF / F₂₅₁ time without GFNI |
|---|---|---|---|---|
| axpy (Σ rᵢMᵢ inner loop) | 0.057 / 0.050 / 0.054 (`vpmaddwd`) | 0.097 / 0.063 / 0.048 | 0.066 / 0.041 / 0.032 | 1.70 / 1.26 / 0.89 |
| Row elimination | 0.099 / 0.076 / 0.067 (u16 Barrett) | (= axpy) | (= axpy) | 0.98 / 0.83 / 0.72 |
| Dot product (variable × variable) | 0.043 / 0.029 / 0.028 | AVX2 shift-xor: 0.251 / 0.214 / 0.198 | 0.098 / 0.069 / 0.053 | 5.8 / 7.4 / 7.1 |

| Σ rᵢMᵢ, pre-expanded, 1 thread | F₂₅₁ AVX2 | GF PSHUFB AVX2 | GF GFNI | Speedup without GFNI |
|---|---:|---:|---:|---:|
| L1 / L3 / L5 (ms) | 0.341 / 1.045 / 2.374 | 0.037 / 0.129 / 0.339 (tables rebuilt per row: 0.246 / 0.503 / 0.970) | 0.029 / 0.127 / 0.327 | 9.2× / 8.1× / 7.0× (per-row tables: 1.4× / 2.1× / 2.4×) |

| Gauss–Jordan, one branch | F₂₅₁ AVX2 | GF PSHUFB AVX2 | GF GFNI | Ratio without GFNI |
|---|---:|---:|---:|---:|
| L1 / L3 / L5 (ms) | 0.287 / 0.791 / 1.722 | 0.593 / 1.340 / 2.446 | 1.085 / 2.406 / 4.503 | 0.48× / 0.59× / 0.70× |

**Verdict for x86 without GFNI: not met.** Σ rᵢMᵢ clears the 1.3× bar at every level, even with tables rebuilt per row. Gauss–Jordan does not clear 1.0× (0.48–0.70×; the GFNI-hidden run gave 0.49×, 0.61× and 0.69×), and variable × variable dot products are 5.8–7.4× slower, so the restructuring of Section 3 would be mandatory on these CPUs.

**Caveats.**

- *Loop structure decides more than the multiply.* The per-element rows and the loop-level results disagree in both directions. F₂₅₁ Σ rᵢMᵢ runs at about 0.14 ns per element against 0.05 for its hot row, probably because its n² u32 accumulator (95 KB at L1) does not stay in L1 cache while GF's u8 accumulator (24 KB) does. GF Gauss–Jordan is slower than its hot row suggests, probably because rows are short (K + 1 = 102–203 bytes) and a nibble table is built for every row. A GF Gauss–Jordan that amortizes the table builds could change the ratio; it was not written.
- *GFNI Gauss–Jordan is suspect.* With GFNI it is slower than with PSHUFB (0.26–0.38× of F₂₅₁), although the GFNI axpy row is faster than PSHUFB. That points at the benchmark kernel, not at GFNI. Do not use the GFNI Gauss–Jordan figure until it is explained.
- *With GFNI (item 4 of Section 4.2):* axpy and dot beat PSHUFB, and Σ rᵢMᵢ is 7.3–11.9× faster than F₂₅₁, so that part holds; Gauss–Jordan does not.
- *Shared VM:* one run on one runner type. Runners vary (Section 4.1).

### 4.4 After the CI run: two benchmark bugs, a new Gauss–Jordan, and an end-to-end skeleton

**Why the GFNI Gauss–Jordan was slower than PSHUFB (argued, from the disassembly).** The Gauss–Jordan rows eliminate rows of length 102 − c, which are unpadded and never a multiple of 16, so every row operation ended in the tail path: `vzeroupper`, a `memcpy` call into a zeroed stack buffer, a 16-byte reload that fails store forwarding, and a byte-wise XOR. That is a roughly constant 10–11 ns per row operation, which matches the CI numbers (about 23 ns per row operation with GFNI against 12.6 with PSHUFB, at every level). GFNI's loop body is tiny, so the serialized tail dominates it; PSHUFB's table build per row is independent work that hides it. A second bug made it worse on x86: the closures passed to the tail helper were not inlined, so every vector operation in the PSHUFB path was a function call. Both are fixed (overlapping-vector tails, `#[target_feature]` on every helper; `objdump` shows no per-vector calls left). The old rows are kept for comparison.

**A constant-time column-major Gauss–Jordan** ([`src/gf.rs`](src/gf.rs), `solve_colmajor`, used for both fields). The 3n × (K+1) system is stored as padded columns. Per pivot column: a masked pivot search gives a one-hot pick; the pivot row is extracted with masked OR-reductions; one multiplier per remaining column (pⱼ·p⁻¹, inverse by a²⁵⁴) is prepared in a batch; then each remaining column gets one whole-column update. So a table is built once per (pivot, column) and applied to all 3n rows, instead of once per (pivot, row) on a short row. No branch or memory index depends on the matrix. It is checked against a branching reference on random, rank-deficient, zero-column, sparse and inconsistent systems up to 468 × 101; the nullspace routine has the same structure. On aarch64 (M5 Pro, load 8–10) it takes 0.134–0.143 / 0.400 / 0.887–0.940 ms in GF(2⁸) at L1 / L3 / L5, against 0.285 / 0.858 / 2.000 ms for the same algorithm in F₂₅₁ (2.0–2.3×) and 0.734 / 1.730 / 4.134 ms for the crate's `ct_solve_unique`.

**No variable × variable products in decaps.** When the backend has no cheap variable × variable product (PSHUFB, or NEON in "x86 schedule" mode), UVᵀ is a sum of outer products and matrix–vector products are column combinations over transposed operands. On NEON this schedule costs 1–5% of decaps time against the PMULL schedule.

**End-to-end skeleton** (`cargo run --release -- e2e`, [`src/e2e.rs`](src/e2e.rs)). Streaming encaps and decaps, single-threaded, in three variants: F₂₅₁ as today, F₂₅₁ with a vectorized public sampler, and GF(2⁸) (NEON; PSHUFB/AVX2 and GFNI on x86). The F₂₅₁ skeleton is bit-exact against `bivine-kem` and runs within 1–6% of it. The aarch64 results are in [analysis/f256_evaluation.md](../../analysis/f256_evaluation.md), Section 3.

**x86 status: correct, not yet timed.** Under QEMU user mode (`-cpu max`: AVX2, no GFNI) the full default mode and the e2e mode at L1/L3/L5 pass, with and without `F256_NO_GFNI=1`; under `-cpu Westmere` (SSSE3 only) they pass on the portable backend; under Rosetta (SSSE3) the default mode and e2e L1 pass. The GFNI backend has passed the same tests only in the `--cfg f256_emulate_gfni` build, which replaces `vgf2p8mulb` with a byte-wise multiply; the instruction itself has not run yet, and the self-test at start-up panics on any mismatch on real hardware. To measure: `bench/f256_kernels/run_x86.sh [output directory]` on an x86-64 Linux machine (it records the CPU, governor and load, then runs the kernel tables and the e2e mode with and without GFNI, and once with `-C target-cpu=native`). The default build is the one to report: `bivine-kem` and the GF(2⁸) backends select AVX2 and GFNI at run time.

### 4.5 Results on an Intel Core i5-12400T (December 2026)

`bench/f256_kernels/run_x86.sh` at commit `4d6c544` on an Intel Core i5-12400T (Alder Lake, 6 cores / 12 threads, AVX2, GFNI, PCLMULQDQ, VPCLMULQDQ, SHA-NI, no AVX-512; Debian 13, Linux 6.12, Rust 1.101, `powersave` governor, pinned with `taskset -c 2`, load average 0.3–0.9). Default build (run-time feature detection).

- **Self-test:** passed on every path, including `vgf2p8mulb` in the GF(2⁸) backends, the solver and nullspace, which is the first execution of the GFNI kernels on hardware. The run with `F256_NO_GFNI=1` passed on the PSHUFB and portable paths.

| Kernel, ns per element (n = 156 / 228 / 306) | F₂₅₁ AVX2 | GF PSHUFB AVX2 (no GFNI) | GF GFNI |
|---|---|---|---|
| axpy | 0.075 / 0.074 / 0.068 | 0.098 / 0.056 / 0.048 | 0.083 / 0.048 / 0.038 |
| Dot product (variable × variable) | 0.052 / 0.041 / 0.036 | AVX2 shift-xor: 0.223 / 0.198 / 0.200 (4.3–5.6× slower) | 0.100 / 0.070 / 0.057 |

| L1 / L3 / L5, one branch, ms | F₂₅₁ | GF PSHUFB (no GFNI) | GF GFNI |
|---|---|---|---|
| Σ rᵢMᵢ, pre-expanded | 0.375 / 1.100 / 2.572 | 0.061 / 0.215 / 0.572 (6.1× / 5.1× / 4.5×) | 0.054 / 0.193 / 0.500 |
| Gauss–Jordan, old per-row design (memcpy tail fixed) | 0.449 / 1.213 / 2.527 | 0.592 / 1.357 / 2.529 (0.76× / 0.89× / 1.00×) | 0.490 / 1.117 / 2.051 (0.92× / 1.09× / 1.23×) |
| Gauss–Jordan, fixed schedule on padded rows | 0.447 / 1.052 / 2.453 | 0.340 / 0.771 / 1.503 (1.31× / 1.36× / 1.63×) | 0.127 / 0.295 / 0.630 (3.5× / 3.6× / 3.9×) |
| Constant-time solve, column-major (`solve_colmajor`) | 0.267 / 0.839 / 1.911 | 0.124 / 0.370 / 0.833 (2.15× / 2.26× / 2.29×) | 0.103 / 0.300 / 0.655 (2.60× / 2.80× / 2.92×) |
| Today's `decaps_core::ct_solve_unique`, for reference | 0.951 / 2.345 / 4.794 | | |

**Verdict for x86 without GFNI: met.** Σ rᵢMᵢ clears 1.3× at every level, and the Gauss–Jordan the decapsulation would use (column-major) clears 1.0× by a factor of more than 2. Variable × variable products remain 4.3–5.6× slower, which is why decaps is built without them (Section 4.4). End to end, GF(2⁸) with PSHUFB is 1.20–1.31× faster for encaps and 1.69–2.02× for decaps than F₂₅₁ with a vectorized sampler; the table is in [analysis/f256_evaluation.md](../../analysis/f256_evaluation.md), Section 3.

**The GFNI anomaly is resolved.** With the `memcpy` tail fixed, GFNI beats PSHUFB in every Gauss–Jordan design (old design 0.92–1.23× of F₂₅₁, against 0.26–0.38× on the first run), as the diagnosis in Section 4.4 predicted.

## 5. Condition 1: checking for secret-indexed table loads in `audit_asm.py` (design note)

Today `scripts/audit_asm.py` checks two things. It finds no hardware division anywhere. On Cortex-M3 it finds no `UMLAL`/`UDIV`, and allows `UMULL` only as a public overflow check.

It does not check the property condition 1 is about: no load whose address depends on field data. A log/exp GF(2⁸) multiply or an S-box lookup would pass the audit unnoticed. Four rules would close the gap. Each one fits the existing per-instruction parser.

- **Rule A: load-to-address dependency.** This is the signature of every table lookup. Within each basic block and loop body:
  1. Mark the destination register of every narrow load (`movzbl`/`movzwl`/`movb`; `ldrb`/`ldrh`/`ldrsb`; `vpextrb`/`umov` from a vector of field data) as *field data*.
  2. Propagate the mark through ALU instructions: and, shift, add, xor, `ubfx`, `uxtb`.
  3. Flag any load or store whose address uses a marked register as base or index. Examples: `movzbl TAB(%rax), %ecx`, `(%rsi,%rax)`, `ldrb w0, [x1, w2, uxtw]`, `ldrb r0, [r1, r2]`.

  Pointer loads (`movq`, 64-bit `ldr`) are not marked, so walking slices of public pointers does not trigger the rule. Loop counters come from immediates and `add #imm`, not from narrow loads, so they stay unmarked.
- **Rule B: no gathers.** Fail on `vpgather*`/`vgather*`, and on SVE gathers if those are ever added.
- **Rule C: no 256-entry tables reachable from field code.**
  1. List the read-only data symbols (`.rodata`, `__const`, `.Lanon.*`) that field and linear-algebra functions reference through `lea sym(%rip)`, `adrp`/`add` or `movw`/`movt :lower16:`.
  2. Fail if any is 256 or 512 bytes (the log/exp shape), unless it is on an allow-list.

  Loading a whole constant vector at a fixed address is fine, so this rule reports and rule A decides. Examples are the 16-byte `RED` tables of the NEON code and `vmovdqa .LCPI0_0(%rip)`.
- **Rule D: predicated memory accesses on Cortex-M3.** A predicated load or store inside an IT block (`ldrbne`, `strne`) skips the bus access when its condition fails, so its time depends on the condition. Flag every predicated load or store.
  - **Current listing.** The only ones are one `ldrbne.w` and one `strbne.w` in the zero-padded tail of `gf256::axpy_swar`. Their condition is `len % 4`, which is public.
  - **Allow-list them by symbol**, or have the audit prove the predicate comes from a length compare.
  - **Predicated data-processing instructions.** The TRM gives these as 1 cycle with no dependence on the condition. Report them, but do not fail on them. The production F₂₅₁ `csub` produces them (`IT LT; MOVLT`: 14 in `f251::reduce_u32`, 21 in `f251::row_elim`).
  - **The GF(2⁸) kernels** needed the `opaque` barrier of Section 2.2 to avoid `IT MI; EORMI` on secret bits.

**Allowed instructions.** `pshufb`/`vpshufb`, `vpermb`, `tbl`/`tbx` and `vgf2p8mulb` take their "table" in a register. They are the approved constant-time constructions and need no rule.

**Scope.** Apply rules A–C to every symbol, as the division check does now. False positives in public parsing code can go on an allow-list by symbol, with a comment.

**Negative test.** The audit's self-test should compile a deliberately bad function under a cfg flag (log/exp-table `gf_mul`, a 256-byte S-box lookup) and require rule A or C to fire on all three targets. Otherwise a broken parser looks like a pass.

## 6. Files

| File | Contents |
|---|---|
| [`src/main.rs`](src/main.rs) | Shared code: references, `Rng`, `bench`, sampling costs, self-test of the portable kernels, per-architecture dispatch |
| [`src/aarch64.rs`](src/aarch64.rs) | NEON kernels (unchanged) |
| [`src/x86.rs`](src/x86.rs) | x86_64 kernels, self-test and tables |
| [`cortex_m3/`](cortex_m3/) | `no_std` portable kernels and their unit tests |
| [`cm3_cycles.py`](cm3_cycles.py) | Static Cortex-M3 cycle estimator |

```sh
cd bench/f256_kernels && cargo run --release                     # aarch64 or x86_64
cd bench/f256_kernels/cortex_m3 && cargo test --release           # portable kernels on the host
cd bench/f256_kernels/cortex_m3 && cargo clippy --release --target thumbv7m-none-eabi -- -D warnings
python3 bench/f256_kernels/cm3_cycles.py                          # static Cortex-M3 estimate
```
