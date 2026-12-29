#!/bin/sh
# F256 / F251 benchmarks on an x86-64 Linux machine: the kernel tables and the e2e skeleton,
# with runtime feature detection (as distributed) and with -C target-cpu=native.
# Usage: bench/f256_kernels/run_x86.sh [output directory]
#   PIN="taskset -c 2"  pin to one core (recommended on a quiet machine)
#   E2E_ROUNDS=25       more interleaved rounds for the e2e table (default 15)
set -eu
cd "$(dirname "$0")"
OUT=${1:-${TMPDIR:-/tmp}/f256_bench_$(hostname)_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$OUT"
PIN=${PIN:-}

{
    echo "== $(date -u) $(hostname)"
    lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|MHz" || true
    for f in ssse3 avx2 gfni pclmulqdq vpclmulqdq avx512bw sha_ni; do
        grep -qw "$f" /proc/cpuinfo && echo "$f: yes" || echo "$f: no"
    done
    cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null | sed 's/^/governor: /' || true
    echo "load average: $(cut -d' ' -f1-3 /proc/loadavg)"
    rustc --version
} | tee "$OUT/cpu.txt"

# 1. Default build: runtime detection (bivine-kem dispatches AVX2 per call with `std`;
#    the GF(2^8) backends are entered through #[target_feature] functions).
cargo build --release
B=./target/release/f256_kernels
$PIN $B | tee "$OUT/kernels.txt"
F256_NO_GFNI=1 $PIN $B | tee "$OUT/kernels_nogfni.txt"
# e2e prints the GFNI and PSHUFB rows side by side when the CPU has GFNI;
# F256_NO_GFNI=1 only drops the GFNI row (kept as a check of the PSHUFB-only path).
$PIN $B e2e | tee "$OUT/e2e.txt"
F256_NO_GFNI=1 E2E_PROFILE=0 $PIN $B e2e | tee "$OUT/e2e_nogfni.txt"

# 2. Native build: the crate's AVX2 dispatch folds to a constant, its kernels inline, and
#    plain loops (conversions, copies) auto-vectorize with AVX2 in both fields.
RUSTFLAGS="-C target-cpu=native" cargo build --release --target-dir target/native
N=./target/native/release/f256_kernels
$PIN $N e2e | tee "$OUT/e2e_native.txt"

echo "results in $OUT"
