# Benchmarks

| Path | What it measures | Feeds |
|---|---|---|
| [compare.py](compare.py) | Best-of-N timings of the crate's benchmark binary, and an interleaved A/B run against any git revision | README benchmark table, paper Table 7 and the shared-core comparison in paper Section 5.2 |
| [profile_attribution.py](profile_attribution.py) | Inclusive time per function from a macOS `sample` call graph | The profile in [analysis/f256_evaluation.md](../analysis/f256_evaluation.md) |
| [f256_kernels/](f256_kernels/) | F₂₅₁ against GF(2⁸) kernels (axpy, row elimination, dot product, Σ rᵢMᵢ, Gauss–Jordan): NEON on aarch64; scalar, AVX2, PSHUFB and GFNI on x86_64 | The kernel tables in [analysis/f256_evaluation.md](../analysis/f256_evaluation.md); the x86 section of [f256_kernels/condition4.md](f256_kernels/condition4.md) |
| [f256_kernels/cm3_cycles.py](f256_kernels/cm3_cycles.py) | Static Cortex-M3 cycle estimate (instruction counts × TRM timings, not a measurement) of the portable kernels in [f256_kernels/cortex_m3/](f256_kernels/cortex_m3/) | The Cortex-M3 section of [f256_kernels/condition4.md](f256_kernels/condition4.md) |

## Crate benchmarks

```sh
python3 bench/compare.py                  # working tree, best of 3
python3 bench/compare.py --runs 5
python3 bench/compare.py --baseline HEAD  # uncommitted changes against the last commit
```

- **What runs:** `compare.py` builds `crates/bivine-kem` in release mode and runs its binary. That is the same as `cargo run --release`, with the default features, including `parallel`.
- **Output:** one row per parameter set. The columns are KeyGen, Encaps and Decaps (streaming and pre-expanded), masked Decaps and bare-metal Decaps.
- **Why best of N:** on a shared machine single runs vary by up to about 25%, so the script reports the minimum of each column and the spread.
- **Baseline runs:** with `--baseline REV`, the script builds REV in a temporary git worktree and alternates the two binaries run by run, so that background load hits both.
  - Rows are matched by parameter-set name and marked `*` when the parameters differ.
  - In that case the comparison is between different instances, not between implementations.
  - To compare implementations on the same parameters, check out the baseline, set its `params.rs` to the current values, and run both binaries by hand.
- **Noise:** columns whose code did not change still move by several percent between runs. Treat small changes as noise unless they repeat.

## Profiles

```sh
cd crates/bivine-kem
cargo build --release --no-default-features --features std   # one thread, easier to read
./target/release/bivine-kem &  sample $! 10 -file /tmp/bivine.sample
python3 ../../bench/profile_attribution.py /tmp/bivine.sample 'squeeze|shake|solve|axpy'
```

`sample` is macOS-only. On Linux, `perf record -g` followed by `perf report --children` gives the same inclusive view.

## F₂₅₁ against GF(2⁸) kernels

```sh
cd bench/f256_kernels && cargo run --release
```

- **Self-test:** the binary first checks every kernel bit for bit against a scalar reference, then prints:
  - hot-cache throughput per element for n = 156, 228 and 306;
  - Σ rᵢMᵢ with pre-expanded Mᵢ;
  - one Gauss–Jordan branch at the v3 sizes;
  - the sampling costs.
- **Threads and dependencies:** it runs on one thread and does not link `bivine-kem`. The F₂₅₁ kernels are copies of `simd.rs` and `field.rs`. Its only dependency is the local [cortex_m3/](f256_kernels/cortex_m3/) crate, which holds the portable kernels.
- **aarch64:** NEON kernels (TBL, PMULL), as in [analysis/f256_evaluation.md](../analysis/f256_evaluation.md).
- **x86_64:**
  - F₂₅₁: scalar and AVX2.
  - GF(2⁸): PSHUFB split-nibble tables (SSSE3 and AVX2), AVX2 shift-and-xor, and the portable kernels.
  - GFNI `vgf2p8mulb` runs only when the CPU has it. `F256_NO_GFNI=1` hides it.
  - The first output lines name the CPU, its features and the paths that ran.
- **Other targets:** the portable kernels only.

### Cortex-M3 (static estimate)

```sh
python3 bench/f256_kernels/cm3_cycles.py              # needs: rustup target add thumbv7m-none-eabi
python3 bench/f256_kernels/cm3_cycles.py --markdown   # summary table
python3 bench/f256_kernels/cm3_cycles.py --show gf256::axpy_swar   # annotated hot loop
```

- **What runs:** the script compiles `cortex_m3/` for `thumbv7m-none-eabi` with `--emit=asm`. It finds each kernel's hot loop and applies the Cortex-M3 TRM instruction timings.
- **Output:** cycles per element as a [best, worst] range, with the instruction mix of each loop.
- **Status:** it is an estimate from the listing, not a measurement.
- **Results and verdict:** [f256_kernels/condition4.md](f256_kernels/condition4.md), together with the x86 design and the CI measurement.

The security side of that evaluation is in [analysis/f256/](../analysis/f256/), including the structural experiments of condition 2 (`structural.py`).
