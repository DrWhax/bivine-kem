# Benchmarks

| Path | What it measures | Feeds |
|---|---|---|
| [compare.py](compare.py) | Best-of-N timings of the crate's benchmark binary, and an interleaved A/B run against any git revision | README benchmark table, paper Table 7 and the shared-core comparison in paper Section 5.2 |
| [profile_attribution.py](profile_attribution.py) | Inclusive time per function from a macOS `sample` call graph | The profile in [analysis/f256_evaluation.md](../analysis/f256_evaluation.md) |
| [f256_kernels/](f256_kernels/) | F₂₅₁ against GF(2⁸) kernels (axpy, row elimination, dot product, Σ rᵢMᵢ, Gauss–Jordan, the constant-time decaps solve): NEON on aarch64; scalar, AVX2, PSHUFB and GFNI on x86_64. With `-- e2e`: an end-to-end Encaps/Decaps skeleton in both fields, calibrated against the crate | The kernel tables in [analysis/f256_evaluation.md](../analysis/f256_evaluation.md); the x86 section of [f256_kernels/condition4.md](f256_kernels/condition4.md) |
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
  - one fixed-schedule Gauss–Jordan branch at the v3 sizes (the original rows);
  - the constant-time solve of the decaps system (pivot search and normalization, 3n × (K+1)): the crate's `ct_solve_unique` against the column-major solver of `src/gf.rs` in F₂₅₁ and in GF(2⁸);
  - the fixed-schedule rows again on rows padded to 32 bytes (no tail path);
  - the sampling costs.
  - The GF(2⁸) self-test covers the backends of `src/gf_neon.rs`, `src/gf_x86.rs` and the portable one: every product, all tail lengths, transposes, and both solvers against a branching reference on random, rank-deficient and inconsistent systems.
- **Threads and dependencies:** one thread. The fixed-schedule kernels are copies of `simd.rs` and `field.rs`. The solve rows and the e2e mode link `bivine-kem` itself, with default features off and `std` on, so `parallel` is off. The other dependency is the local [cortex_m3/](f256_kernels/cortex_m3/) crate, which holds the portable kernels.
- **aarch64:** NEON kernels (TBL, PMULL), as in [analysis/f256_evaluation.md](../analysis/f256_evaluation.md).
- **x86_64:**
  - F₂₅₁: scalar and AVX2.
  - GF(2⁸): PSHUFB split-nibble tables (SSSE3 and AVX2), AVX2 shift-and-xor, and the portable kernels.
  - GFNI `vgf2p8mulb` runs only when the CPU has it. `F256_NO_GFNI=1` (any value) hides it.
  - The first output lines name the CPU, its features and the paths that ran.
- **Other targets:** the portable kernels only.

### End-to-end skeleton (`-- e2e`)

```sh
cd bench/f256_kernels && cargo run --release -- e2e
E2E_ROUNDS=25 E2E_LEVELS=0 cargo run --release -- e2e   # more rounds, L1 only
```

- **What it is:** Encaps and Decaps on one thread at L1, L3 and L5, following the order of operations in `kem.rs` and `decaps_core.rs`.
  - **F₂₅₁ as today:** the crate's XOF, `simd` and `decaps_core` pieces. It is checked bit for bit against `kem::encaps_deterministic` and `kem::decaps`, including implicit rejection.
  - **F₂₅₁ with a vectorized public rejection sampler** (the fair baseline). The sampler is bit-exact to `squeeze_fp_public(_4)`.
  - **That baseline plus the column-major Gauss–Jordan.**
  - **GF(2⁸)** on each backend this CPU has: bytes are used directly, with no rejection or reduction. Each backend gets a round-trip and implicit-rejection check, and all backends must agree with the portable one.
- **Output:**
  - the CPU line, the feature flags and the load average;
  - a table of the best and median times over interleaved rounds;
  - the calibration ratio (skeleton ÷ real crate);
  - the speedups;
  - a per-phase profile (`E2E_PROFILE=0` turns it off).

### x86-64 Linux

```sh
git clone <repo> && cd <repo>          # or rsync the working tree
rustup update stable                   # a recent stable (developed with 1.101)
bench/f256_kernels/run_x86.sh          # writes cpu.txt, kernels*.txt, e2e*.txt to a temp directory
PIN="taskset -c 2" E2E_ROUNDS=25 bench/f256_kernels/run_x86.sh ~/f256_results   # pinned, more rounds
```

The script runs these commands in `bench/f256_kernels`:

```sh
cargo build --release
./target/release/f256_kernels                      # kernel tables (GFNI rows if the CPU has GFNI)
F256_NO_GFNI=1 ./target/release/f256_kernels       # same, GFNI hidden
./target/release/f256_kernels e2e                  # e2e: GFNI and PSHUFB rows side by side
F256_NO_GFNI=1 ./target/release/f256_kernels e2e   # e2e, PSHUFB only
RUSTFLAGS="-C target-cpu=native" cargo build --release --target-dir target/native
./target/native/release/f256_kernels e2e           # e2e, native build
```

- **`-C target-cpu=native` is not required.**
  - With `std`, `bivine-kem` picks AVX2 at run time on every kernel call: `is_x86_feature_detected!("avx2")`, then a non-inlined `#[target_feature(enable = "avx2")]` function. The 4-way Keccak is dispatched the same way.
  - The GF(2⁸) backends are entered through their own `#[target_feature]` functions, so the default build measures what a distributed binary would run.
- **What the native build changes:**
  - the crate's detection folds to a constant;
  - its kernels can inline;
  - plain loops (conversions, copies, XORs) auto-vectorize with AVX2 in both fields.
- Report the default build. Use the native run to see how much the F₂₅₁ side gains from inlining.
- **Checking the GFNI backend without GFNI hardware:** build with `RUSTFLAGS="--cfg f256_emulate_gfni"`.
  - `vgf2p8mulb` then becomes a byte-wise multiply, and the backend is selected on any AVX2 CPU.
  - The self-test and the e2e checks then cover the rest of its code.
  - Use this for correctness only, never for timings. It runs under `qemu-x86_64 -cpu max`, which has AVX2 but no GFNI.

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
