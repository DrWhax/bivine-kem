# Benchmarks

| Path | What it measures | Feeds |
|---|---|---|
| [compare.py](compare.py) | Best-of-N timings of the crate's benchmark binary, and an interleaved A/B run against any git revision | README benchmark table, paper Table 7 and the core-vs-v2 comparison in paper Section 5.2 |
| [profile_attribution.py](profile_attribution.py) | Inclusive time per function from a macOS `sample` call graph | The profile in [analysis/f256_evaluation.md](../analysis/f256_evaluation.md) |
| [f256_kernels/](f256_kernels/) | F₂₅₁ against GF(2⁸) NEON kernels (axpy, row elimination, dot product, Σ rᵢMᵢ, Gauss–Jordan), aarch64 only | The kernel tables in [analysis/f256_evaluation.md](../analysis/f256_evaluation.md) |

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

- **Self-test:** the binary first checks every NEON kernel bit for bit against a scalar reference, then prints three tables:
  - hot-cache throughput per element for n = 156, 228 and 306;
  - Σ rᵢMᵢ with pre-expanded Mᵢ;
  - one Gauss–Jordan branch at the v3 sizes.
- **Threads and dependencies:** it runs on one thread and does not link `bivine-kem`. The F₂₅₁ kernels are copies of `simd.rs` and `field.rs`.
- **Platform:** it builds only on aarch64.

The security side of that evaluation is in [analysis/f256/](../analysis/f256/).
