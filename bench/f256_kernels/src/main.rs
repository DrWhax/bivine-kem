//! Micro-benchmark: F_251 (current BiVine kernels) vs GF(2^8) = F_2[x]/(x^8+x^4+x^3+x+1).
//! Run it with `cargo run --release` in `bench/f256_kernels`; `cargo run --release -- e2e` runs
//! the end-to-end skeleton benchmark instead (`src/e2e.rs`). Dependencies: `cortex_m3/` (the
//! portable constant-time kernels that `cm3_cycles.py` analyses for Cortex-M3) and
//! `bivine-kem` itself (default features off, `std` on: single thread), for the F_251 solve
//! rows and the e2e calibration.
//!
//! - aarch64 (`src/aarch64.rs`): the NEON kernels (TBL, PMULL) that produced the kernel tables
//!   of `analysis/f256_evaluation.md`.
//! - x86_64 (`src/x86.rs`): F_251 scalar and AVX2 (copies of `simd.rs`) against GF(2^8) with
//!   PSHUFB split-nibble tables (SSSE3, AVX2), AVX2 shift-and-xor, the portable kernels, and
//!   GFNI `vgf2p8mulb` when the CPU has it (runtime detection). See `condition4.md`.
//! - other targets: the portable kernels only.
//! - `src/gf.rs`, `src/gf_neon.rs`, `src/gf_x86.rs`: the GF(2^8) backend trait (NEON, PSHUFB,
//!   GFNI, portable) and the constant-time column-major Gauss-Jordan used by the solve rows and
//!   by the e2e skeleton.
//!
//! Every target first checks each kernel bit for bit against a scalar reference, then prints
//! hot-cache throughput, the encaps-shaped kernel C = sum_i r_i M_i, the Gauss-Jordan rows
//! (aarch64 and x86_64) and the sampling costs.

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod x86;
mod e2e;
mod gf;
#[cfg(target_arch = "aarch64")]
mod gf_neon;
#[cfg(target_arch = "x86_64")]
mod gf_x86;

#[allow(dead_code)]
mod keccak {
    include!("keccak.rs");
    pub fn perm(s: &mut [u64; 25]) { keccak_f1600(s) }
}
use std::hint::black_box;
use std::time::Instant;

// ---------------------------------------------------------------- scalar references
const POLY: u16 = 0x11B;

#[inline]
fn gf_mul_ref(a: u8, b: u8) -> u8 {
    // constant-time shift-and-xor (reference only)
    let mut r: u16 = 0;
    let a = a as u16;
    for i in 0..8 {
        let bit = ((b >> i) & 1) as u16;
        r ^= (a << i) & 0u16.wrapping_sub(bit);
    }
    for i in (8..15).rev() {
        let bit = (r >> i) & 1;
        r ^= (POLY << (i - 8)) & 0u16.wrapping_sub(bit);
    }
    r as u8
}

#[inline]
fn f251_from_u32(x: u32) -> u8 {
    let q = ((x as u64) * 17_111_423u64) >> 32;
    let mut r = (x as u64) - q * 251;
    // two constant-time conditional subtractions
    for _ in 0..2 {
        let d = r.wrapping_sub(251);
        let m = 0u64.wrapping_sub(d >> 63);
        r = d.wrapping_add(251 & m);
    }
    r as u8
}

/// Final reduction as done in kem.rs: `acc.iter().map(|&x| Fp::from_u32(x))`.
#[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
#[inline(never)]
fn f251_reduce_u32_scalar(acc: &[u32], out: &mut [u8]) {
    for (o, &a) in out.iter_mut().zip(acc.iter()) {
        *o = f251_from_u32(a);
    }
}

// ---------------------------------------------------------------- helpers
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 56) as u8
    }
    fn f251(&mut self) -> u8 {
        loop {
            let b = self.byte();
            if b < 251 {
                return b;
            }
        }
    }
}

fn bench<F: FnMut()>(mut f: F, _min_ms: f64) -> f64 {
    // calibrate to ~4 ms per sample, then best of 40 samples (robust to background load)
    let mut iters = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        if t.elapsed().as_secs_f64() * 1e3 > 4.0 {
            break;
        }
        iters *= 2;
    }
    let mut best = f64::MAX;
    for _ in 0..40 {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e9 / iters as f64);
    }
    best
}

/// SHAKE and rejection-sampling costs (portable: scalar Keccak, scalar rejection loop).
fn sampling_costs(rng: &mut Rng) {
    println!("\n== Sampling costs (scalar Keccak-f[1600] as in xof.rs; rejection loop as in squeeze_fp_public) ==");
    let mut st = [0u64; 25];
    let t_perm = bench(|| { keccak::perm(black_box(&mut st)); }, 50.0);
    println!("scalar Keccak-f[1600]: {:.1} ns/permutation", t_perm);
    for &(name, o, n, k, re) in &[("L1", 52usize, 156usize, 101usize, 40usize), ("L3", 76, 228, 152, 60), ("L5", 102, 306, 202, 82)] {
        let uv = 2 * n * re; // U and V elements
        let perms251 = ((8 * uv + 8 * k) as f64 / 136.0).ceil();
        let perms256 = ((uv + k) as f64 / 136.0).ceil();
        // public expansion: K * (n^2 - o^2) elements; rejection compaction loop vs plain copy
        let cnt = k * (n * n - o * o);
        let raw: Vec<u8> = (0..cnt + cnt / 40 + 256).map(|_| rng.byte()).collect();
        let mut outv = vec![0u8; cnt];
        let t_rej = bench(|| {
            let mut filled = 0usize;
            let mut pos = 0usize;
            while filled < cnt {
                let need = cnt - filled;
                let req = core::cmp::min(256, need + (need >> 4) + 16);
                for &b in &raw[pos..pos + req] {
                    if b < 251 {
                        outv[filled] = b;
                        filled += 1;
                        if filled == cnt { break; }
                    }
                }
                pos += req;
            }
            black_box(&outv);
        }, 50.0);
        let t_cpy = bench(|| { outv.copy_from_slice(&raw[..cnt]); black_box(&outv); }, 50.0);
        let perms_pub251 = (cnt as f64 * 256.0 / 251.0 / 168.0).ceil();
        let perms_pub256 = (cnt as f64 / 168.0).ceil();
        println!("{name}: SHAKE256 for (r,U,V): F251 {perms251:.0} perms ({:.3} ms) vs F256 {perms256:.0} perms ({:.3} ms) | public expansion {cnt} elems: SHAKE128 perms F251 >= {perms_pub251:.0} vs F256 {perms_pub256:.0}; rejection loop {:.3} ms vs copy {:.3} ms",
            perms251 * t_perm / 1e6, perms256 * t_perm / 1e6, t_rej / 1e6, t_cpy / 1e6);
    }
}

/// Check the portable constant-time kernels of `cortex_m3/` (the Cortex-M3 candidates) against
/// the scalar references: every product exhaustively, the slice kernels on random data.
fn portable_self_test() {
    use f256_cm3::{f251, gf256};
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            assert_eq!(gf256::mul(a, b), gf_mul_ref(a, b), "cm3 gf256::mul {a} {b}");
        }
    }
    for a in 0..251u32 {
        for b in 0..251u32 {
            assert_eq!(f251::mul(a as u8, b as u8) as u32, a * b % 251, "cm3 f251::mul {a} {b}");
        }
    }
    let mut rng = Rng(0x0bad_cafe_1234_5678);
    for len in [1usize, 3, 4, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 156, 228, 306] {
        let a: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
        let b: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
        let dexp = a.iter().zip(&b).fold(0u8, |s, (&x, &y)| s ^ gf_mul_ref(x, y));
        assert_eq!(gf256::dot_clmul(&a, &b), dexp, "cm3 dot_clmul len {len}");
        assert_eq!(gf256::dot_swar16(&a, &b), dexp, "cm3 dot_swar16 len {len}");
        assert_eq!(gf256::dot_bitsliced(&a, &b), dexp, "cm3 dot_bitsliced len {len}");
        for c in [0u8, 1, 2, 0x53, 0xCA, 0xFF] {
            let mut d = b.clone();
            gf256::axpy_swar(&mut d, c, &a);
            let e: Vec<u8> = b.iter().zip(&a).map(|(&y, &x)| y ^ gf_mul_ref(c, x)).collect();
            assert_eq!(d, e, "cm3 axpy_swar len {len} c {c}");
        }
        let kept: Vec<u8> = a.iter().copied().filter(|&x| x < 251).collect();
        let mut out = vec![0u8; kept.len()];
        assert_eq!(f251::reject_public(&a, &mut out), kept.len());
        assert_eq!(out, kept, "cm3 reject_public len {len}");
        let a: Vec<u8> = (0..len).map(|_| rng.f251()).collect();
        let b: Vec<u8> = (0..len).map(|_| rng.f251()).collect();
        let dexp = (a.iter().zip(&b).map(|(&x, &y)| x as u64 * y as u64).sum::<u64>() % 251) as u8;
        assert_eq!(f251::dot(&a, &b), dexp, "cm3 f251::dot len {len}");
        let mut acc = vec![12345u32; len];
        f251::axpy_u32(&mut acc, 250, &a);
        let mut red = vec![0u8; len];
        f251::reduce_u32(&acc, &mut red);
        for j in 0..len {
            assert_eq!(acc[j], 12345 + 250 * a[j] as u32);
            assert_eq!(red[j] as u32, acc[j] % 251);
        }
        for f in [0u8, 1, 77, 250] {
            let mut d = b.clone();
            f251::row_elim(&mut d, f, &a);
            for j in 0..len {
                let e = (b[j] as u32 + 251 * 250 - f as u32 * a[j] as u32) % 251;
                assert_eq!(d[j] as u32, e, "cm3 f251::row_elim len {len} f {f}");
            }
        }
    }
    println!("self-test OK (portable constant-time kernels of cortex_m3/ bit-exact vs scalar)");
}

/// Targets without SIMD kernels here: time the portable kernels only.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn run_portable() {
    use f256_cm3::{f251, gf256};
    let mut rng = Rng(0xdead_beef_cafe_f00d);
    println!("\n== Portable constant-time kernels (cortex_m3/), ns per element, hot cache ==");
    println!("{:>4} | {:>14} {:>14} {:>14} | {:>14} {:>14} {:>14}",
        "n", "F251 axpy_u32", "F251 rowelim", "GF axpy SWAR", "F251 dot", "GF dot SWAR16", "GF dot bitsl");
    for &n in &[156usize, 228, 306] {
        let s251: Vec<u8> = (0..n).map(|_| rng.f251()).collect();
        let s256: Vec<u8> = (0..n).map(|_| rng.byte()).collect();
        let mut acc32 = vec![0u32; n];
        let mut acc8 = vec![0u8; n];
        let mut row = s251.clone();
        let per = |t: f64| t / n as f64;
        let t1 = bench(|| f251::axpy_u32(black_box(&mut acc32), 77, black_box(&s251)), 20.0);
        let t2 = bench(|| f251::row_elim(black_box(&mut row), 77, black_box(&s251)), 20.0);
        let t3 = bench(|| gf256::axpy_swar(black_box(&mut acc8), 0x53, black_box(&s256)), 20.0);
        let t4 = bench(|| { black_box(f251::dot(black_box(&s251), black_box(&s251))); }, 20.0);
        let t5 = bench(|| { black_box(gf256::dot_swar16(black_box(&s256), black_box(&s256))); }, 20.0);
        let t6 = bench(|| { black_box(gf256::dot_bitsliced(black_box(&s256), black_box(&s256))); }, 20.0);
        println!("{n:>4} | {:>9.3} ns/e {:>9.3} ns/e {:>9.3} ns/e | {:>9.3} ns/e {:>9.3} ns/e {:>9.3} ns/e",
            per(t1), per(t2), per(t3), per(t4), per(t5), per(t6));
    }
    sampling_costs(&mut rng);
}

/// Self-test of the GF(2^8) backends, the column-major solvers and the vector sampler.
fn gf_self_test() {
    let mut rng = Rng(0x6a09_e667_f3bc_c908);
    gf::self_test_portable(&mut rng);
    let impls = e2e::gf_impls();
    for g in &impls {
        (g.self_test)(&mut rng);
    }
    e2e::self_test_sampler();
    let names: Vec<&str> = impls.iter().map(|g| g.name).collect();
    println!("self-test OK (GF(2^8) backends {}: kernels exhaustive, solve and nullspace vs reference; vector F251 sampler bit-exact)", names.join(", "));
}

fn main() {
    if std::env::args().skip(1).any(|a| a == "e2e") {
        e2e::run();
        return;
    }
    portable_self_test();
    gf_self_test();
    #[cfg(target_arch = "aarch64")]
    aarch64::run();
    #[cfg(target_arch = "x86_64")]
    x86::run();
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    run_portable();
}
