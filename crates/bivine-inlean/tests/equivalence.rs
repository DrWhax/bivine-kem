//! Rust <-> Lean (via `inlean`) differential equivalence suite.
//!
//! Every `*_verified` function is compiled from a Lean 4 model by `inlean::lean!` after the
//! Lean kernel has checked its theorems during `cargo build`. Each test below runs a model and
//! the `bivine-kem` function it models on the same inputs and requires bit-exact agreement.
//! Inputs are exhaustive over all bytes / byte pairs where that is cheap, randomized otherwise,
//! and real decapsulation data: keys, ciphertexts, the Step-1 projection, both kernels, both
//! column-major systems, the FO decision and the whole of `decaps_core`.
//!
//! `bivine-kem` keeps a few of the modelled gadgets private (`masked::isw_mul_ref`,
//! `masked::isw_inv_and_nz`, `masked::sec_mux_32`, the keyed poison; the models cover their
//! 3-share instances, `D = 3`). For those the test builds a mirror of the Rust code from the
//! public field operations and the public `baremetal` gadgets, and compares the model with the
//! mirror.

use bivine_inlean::{
    ct_decaps_masked3_select_ss_verified, ct_eq_slice_verified, ct_nonzero_mask_verified,
    ct_project_y_verified, ct_select_slice_verified, ct_select_verified, ct_zero_mask_verified,
    fo_decide_verified, fo_output_verified, gf_add_verified, gf_clmul8_verified,
    gf_ct_right_nullspace_fixed_verified, gf_ct_solve_colmajor_verified,
    gf_ct_solve_unique_verified, gf_dot_slice_verified, gf_inv_verified,
    gf_isw_inv_and_nz3_verified, gf_isw_mul3_verified, gf_isw_refresh3_verified, gf_mul_verified,
    gf_nonzero_from_u64_verified, gf_reduce15_verified, gf_row_elim_verified, gf_xtime_verified,
    keyed_poison3_verified, params_validate_verified, sec_and3_u64_verified,
};
use bivine_kem::baremetal::{isw_refresh3_fp_nostd, sec_and3_u64_nostd};
use bivine_kem::decaps_core::{
    self, CoreFaults, FoDecision, SkView, StreamPasses, ct_solve_colmajor, ct_solve_unique,
    fo_decide, fo_output, pad32, solve_scratch_fp_len, solve_scratch_u8_len,
    solve_unique_scratch_fp_len, system_stride,
};
use bivine_kem::domain;
use bivine_kem::field::{
    Fp, clmul8, ct_eq_bytes, ct_nonzero_fp_from_u64, ct_select_32_mask, reduce15,
};
use bivine_kem::kem::{SecretKey, decaps, encaps_deterministic, expand_public_blocks, keygen_deterministic};
use bivine_kem::linalg::Matrix;
use bivine_kem::params::{ENCAPS_SEED_BYTES, KEYGEN_SEED_BYTES, Params, REJ_SEED_BYTES};
use bivine_kem::simd::{axpy, ct_row_elim, dot_fp};

// ============================================================================
// Helpers
// ============================================================================

/// SplitMix64 PRNG for reproducible inputs.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }
    fn byte(&mut self) -> u8 {
        self.next_u64() as u8
    }
    fn nonzero(&mut self) -> u8 {
        1 + (self.next_u64() % 255) as u8
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.byte()).collect()
    }
}

fn f(x: u8) -> Fp {
    Fp::new(x)
}

fn fp_vec(v: &[u8]) -> Vec<Fp> {
    v.iter().map(|&x| Fp::new(x)).collect()
}

fn fp_bytes(v: &[Fp]) -> Vec<u8> {
    v.iter().map(|x| x.value()).collect()
}

// ============================================================================
// Field kernels (`gf256.rs`, `lib.rs`): exhaustive
// ============================================================================

#[test]
fn test_field_kernels_exhaustive() {
    for a in 0..=255u8 {
        let fa = f(a);
        assert_eq!(gf_xtime_verified(a), (fa * f(2)).value(), "xtime({a:#04x})");
        assert_eq!(gf_inv_verified(a), fa.inv().value(), "inv({a:#04x})");
        assert_eq!(ct_zero_mask_verified(a), fa.ct_is_zero_mask(), "zero mask({a:#04x})");
        assert_eq!(ct_nonzero_mask_verified(a), fa.ct_is_nonzero_mask(), "nonzero mask({a:#04x})");
        for b in 0..=255u8 {
            let fb = f(b);
            assert_eq!(gf_clmul8_verified(a, b), clmul8(a, b), "clmul8({a:#04x}, {b:#04x})");
            assert_eq!(gf_mul_verified(a, b), (fa * fb).value(), "{a:#04x} * {b:#04x}");
            assert_eq!(gf_add_verified(a, b), (fa + fb).value());
            assert_eq!(gf_add_verified(a, b), (fa - fb).value());
            for mask in 0..=255u8 {
                assert_eq!(ct_select_verified(a, b, mask), Fp::ct_select(fa, fb, mask).value());
            }
        }
    }
    for x in 0..=u16::MAX {
        assert_eq!(gf_reduce15_verified(x), reduce15(x), "reduce15({x:#06x})");
    }
}

#[test]
fn test_nonzero_sampler() {
    let mut rng = Rng(0x7361_6d70_6c65_7231);
    let mut inputs = vec![0u64, 1, 254, 255, 256, 509, 510, 511, 65535, 65536, u64::MAX, u64::MAX - 1];
    inputs.extend((0..8).map(|i| 0xFFu64 << (8 * i)));
    inputs.extend((0..8).map(|i| 0xFEu64 << (8 * i)));
    inputs.extend((1..=8).map(|n| u64::MAX >> (64 - 8 * n)));
    inputs.extend((0..300_000).map(|_| rng.next_u64()));
    for x in inputs {
        assert_eq!(
            gf_nonzero_from_u64_verified(x),
            ct_nonzero_fp_from_u64(x).value(),
            "ct_nonzero_fp_from_u64({x:#x})"
        );
    }
}

#[test]
fn test_row_elim_and_dot_slices() {
    let mut rng = Rng(0x726f_7765_6c69_6d31);
    for _ in 0..6000 {
        let len = rng.below(200);
        let (dst, piv, b) = (rng.bytes(len), rng.bytes(len), rng.bytes(len));
        let c = rng.byte();
        let lean = gf_row_elim_verified(&dst, c, &piv);
        let mut d1 = fp_vec(&dst);
        ct_row_elim(&mut d1, f(c), &fp_vec(&piv));
        let mut d2 = fp_vec(&dst);
        axpy(&mut d2, f(c), &fp_vec(&piv));
        assert_eq!(lean, fp_bytes(&d1), "ct_row_elim (len {len})");
        assert_eq!(lean, fp_bytes(&d2), "axpy (len {len})");
        assert_eq!(
            gf_dot_slice_verified(&dst, &b),
            dot_fp(&fp_vec(&dst), &fp_vec(&b)).value(),
            "dot_fp (len {len})"
        );
    }
}

// ============================================================================
// Masking gadgets (`gf256.rs`, `lib.rs`, `decaps_refinement.rs`)
// ============================================================================

/// The ISW share computation of `masked::isw_mul_ref` on `a` and an already refreshed `b`.
fn isw_core3(a: [Fp; 3], b: [Fp; 3], r01: Fp, r02: Fp, r12: Fp) -> [Fp; 3] {
    let z01 = r01 + a[0] * b[1] + a[1] * b[0];
    let z02 = r02 + a[0] * b[2] + a[2] * b[0];
    let z12 = r12 + a[1] * b[2] + a[2] * b[1];
    [a[0] * b[0] + r01 + r02, a[1] * b[1] + z01 + r12, a[2] * b[2] + z02 + z12]
}

/// Mirror of `masked::isw_mul_ref`: refresh `b` with the first three mask draws, then the ISW
/// product with the next three.
fn isw_mul3_mirror(a: [Fp; 3], b: [Fp; 3], r: &[u8]) -> [Fp; 3] {
    let br = isw_refresh3_fp_nostd(b, f(r[0]), f(r[1]), f(r[2]));
    isw_core3(a, br, f(r[3]), f(r[4]), f(r[5]))
}

fn sq3(a: [Fp; 3]) -> [Fp; 3] {
    [a[0] * a[0], a[1] * a[1], a[2] * a[2]]
}

/// Mirror of `masked::isw_inv_and_nz` with the 30 mask draws taken from `r` in order.
fn isw_inv_and_nz3_mirror(x1: [Fp; 3], r: &[u8]) -> ([Fp; 3], [Fp; 3]) {
    let x2 = sq3(x1);
    let x3 = isw_mul3_mirror(x2, x1, &r[0..6]);
    let x12 = sq3(sq3(x3));
    let x15 = isw_mul3_mirror(x12, x3, &r[6..12]);
    let x240 = sq3(sq3(sq3(sq3(x15))));
    let x252 = isw_mul3_mirror(x240, x12, &r[12..18]);
    let x254 = isw_mul3_mirror(x252, x2, &r[18..24]);
    let x255 = isw_mul3_mirror(x254, x1, &r[24..30]);
    (x254, x255)
}

fn bytes3(x: [Fp; 3]) -> (u8, (u8, u8)) {
    (x[0].value(), (x[1].value(), x[2].value()))
}

#[test]
fn test_masking_gadgets() {
    let mut rng = Rng(0x6d61_736b_6564_3331);
    for _ in 0..100_000 {
        let a = [f(rng.byte()), f(rng.byte()), f(rng.byte())];
        let b = [f(rng.byte()), f(rng.byte()), f(rng.byte())];
        let (r01, r02, r12) = (rng.byte(), rng.byte(), rng.byte());
        assert_eq!(
            gf_isw_refresh3_verified(a[0].value(), a[1].value(), a[2].value(), r01, r02, r12),
            bytes3(isw_refresh3_fp_nostd(a, f(r01), f(r02), f(r12)))
        );
        assert_eq!(
            gf_isw_mul3_verified(
                a[0].value(),
                a[1].value(),
                a[2].value(),
                b[0].value(),
                b[1].value(),
                b[2].value(),
                r01,
                r02,
                r12
            ),
            bytes3(isw_core3(a, b, f(r01), f(r02), f(r12)))
        );
        let w: [u64; 9] = core::array::from_fn(|_| rng.next_u64());
        let (c0, (c1, c2)) = sec_and3_u64_verified(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8]);
        assert_eq!([c0, c1, c2], sec_and3_u64_nostd([w[0], w[1], w[2]], [w[3], w[4], w[5]], w[6], w[7], w[8]));
        // Keyed poison of `masked::zero_and_poison`: `poison_s ^= key_s` share by share.
        let (p0, (p1, p2)) = keyed_poison3_verified(w[0], w[1], w[2], w[3], w[4], w[5]);
        assert_eq!([p0, p1, p2], [w[0] ^ w[3], w[1] ^ w[4], w[2] ^ w[5]]);
    }
    // The 3-share inverse / nonzero chain, including every unshared value.
    for i in 0..20_000usize {
        let x = if i < 256 { i as u8 } else { rng.byte() };
        let (s0, s1) = (rng.byte(), rng.byte());
        let x1 = [f(s0), f(s1), f(x ^ s0 ^ s1)];
        let r = rng.bytes(30);
        let (inv, nz) = gf_isw_inv_and_nz3_verified(x1[0].value(), x1[1].value(), x1[2].value(), &r);
        let (inv_m, nz_m) = isw_inv_and_nz3_mirror(x1, &r);
        assert_eq!((inv, nz), (bytes3(inv_m), bytes3(nz_m)), "isw_inv_and_nz3, x = {x:#04x}");
        assert_eq!(inv.0 ^ inv.1.0 ^ inv.1.1, f(x).inv().value());
        assert_eq!(nz.0 ^ nz.1.0 ^ nz.1.1, u8::from(x != 0));
    }
}

/// Mirror of `masked::sec_mux_32`, recombined: per 8-byte word, `out = b ^ sec_and3(sel, a ^ b)`
/// share by share with the masks `r01, r02, r12`; returns the XOR of the three output shares.
fn sec_mux3_mirror(a: [&[u8]; 3], b: [&[u8]; 3], sel: [u8; 3], r: [&[u8]; 3]) -> Vec<u8> {
    let word = |s: &[u8], w: usize| u64::from_le_bytes(s[w * 8..w * 8 + 8].try_into().unwrap());
    let sel_w = sel.map(|s| u64::from_le_bytes([s; 8]));
    let mut out = Vec::new();
    for w in 0..a[0].len() / 8 {
        let d = [
            word(a[0], w) ^ word(b[0], w),
            word(a[1], w) ^ word(b[1], w),
            word(a[2], w) ^ word(b[2], w),
        ];
        let p = sec_and3_u64_nostd(sel_w, d, word(r[0], w), word(r[1], w), word(r[2], w));
        let o = (word(b[0], w) ^ p[0]) ^ (word(b[1], w) ^ p[1]) ^ (word(b[2], w) ^ p[2]);
        out.extend_from_slice(&o.to_le_bytes());
    }
    out
}

#[test]
fn test_slice_select_equality_and_masked_mux() {
    let mut rng = Rng(0x736c_6963_6573_3331);
    let mask = |eq: bool| if eq { 0xFFu8 } else { 0x00 };
    for _ in 0..20_000 {
        let ss_ok: [u8; 32] = core::array::from_fn(|_| rng.byte());
        let ss_rej: [u8; 32] = core::array::from_fn(|_| rng.byte());
        for m in [0x00u8, 0xFF, rng.byte()] {
            assert_eq!(ct_select_slice_verified(ss_ok, ss_rej, m), ct_select_32_mask(&ss_ok, &ss_rej, m).to_vec());
        }
        // Equality: equal, one byte apart, and different lengths.
        let len = rng.below(80);
        let a = rng.bytes(len);
        let mut b = a.clone();
        assert_eq!(ct_eq_slice_verified(&a, &b), mask(ct_eq_bytes(&a, &b)));
        if len > 0 {
            let i = rng.below(len);
            b[i] ^= rng.nonzero();
            assert_eq!(ct_eq_slice_verified(&a, &b), mask(ct_eq_bytes(&a, &b)));
        }
        let clen = rng.below(80);
        let c = rng.bytes(clen);
        assert_eq!(ct_eq_slice_verified(&a, &c), mask(ct_eq_bytes(&a, &c)));

        // 3-share masked output selection: the selector shares XOR to 0x00 or 0xFF.
        let sel_v = if rng.byte() & 1 == 0 { 0x00u8 } else { 0xFF };
        let (m0, m1) = (rng.byte(), rng.byte());
        let sel = [m0, m1, sel_v ^ m0 ^ m1];
        let ok: [Vec<u8>; 3] = core::array::from_fn(|_| rng.bytes(32));
        let rej: [Vec<u8>; 3] = core::array::from_fn(|_| rng.bytes(32));
        let r: [Vec<u8>; 3] = core::array::from_fn(|_| rng.bytes(32));
        let got = ct_decaps_masked3_select_ss_verified(
            &ok[0], &ok[1], &ok[2], &rej[0], &rej[1], &rej[2], sel[0], sel[1], sel[2], &r[0], &r[1], &r[2],
        );
        let mirror = sec_mux3_mirror([&ok[0], &ok[1], &ok[2]], [&rej[0], &rej[1], &rej[2]], sel, [&r[0], &r[1], &r[2]]);
        assert_eq!(got, mirror);
        let want: Vec<u8> = (0..32)
            .map(|i| {
                if sel_v == 0xFF { ok[0][i] ^ ok[1][i] ^ ok[2][i] } else { rej[0][i] ^ rej[1][i] ^ rej[2][i] }
            })
            .collect();
        assert_eq!(got, want);
    }
}

#[test]
fn test_params_validate() {
    let mut rng = Rng(0x7061_7261_6d73_3331);
    let check = |o: usize, n: usize, k: usize, r_e: usize| {
        let p = Params { name: "test", id: 0, o, n, k, r_e };
        assert_eq!(
            params_validate_verified(o as u64, n as u64, k as u64, r_e as u64),
            p.validate(),
            "o={o} n={n} k={k} r_e={r_e}"
        );
        p.validate()
    };
    for p in [Params::TOY, Params::BIVINE_128, Params::BIVINE_192, Params::BIVINE_256] {
        assert!(check(p.o, p.n, p.k, p.r_e));
    }
    let mut valid = 0usize;
    for _ in 0..300_000 {
        let o = rng.below(1100);
        let n = match rng.below(3) {
            0 => rng.below(4200),
            _ => o + rng.below(400),
        };
        let k = match rng.below(3) {
            0 => rng.below(300),
            _ => 250 + rng.below(8),
        };
        let r_e = rng.below(o + 5);
        valid += check(o, n, k, r_e) as usize;
    }
    // Boundaries of every bound (`o`, `n`, `k <= 254`, `k <= v`, `v >= 4`, `r_e + 3 <= o`).
    for (o, n, k, r_e) in [
        (1024, 4096, 254, 6),
        (1025, 4096, 254, 6),
        (1024, 4097, 254, 6),
        (300, 600, 254, 6),
        (300, 600, 255, 6),
        (10, 30, 20, 7),
        (10, 30, 20, 8),
        (10, 30, 21, 6),
        (10, 14, 4, 6),
        (10, 13, 3, 6),
        (0, 10, 1, 0),
        (5, 5, 1, 1),
        (10, 30, 0, 6),
        (10, 30, 20, 0),
    ] {
        check(o, n, k, r_e);
    }
    assert!(valid > 10_000, "{valid}");
}

// ============================================================================
// Constant-time linear algebra (`gf256_gauss_jordan.rs`)
// ============================================================================

/// Row-major `rows x cols` product `L * R` over GF(2^8) (rank <= inner).
fn gf_mat_mul(l: &[u8], r: &[u8], rows: usize, inner: usize, cols: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            let mut acc = Fp::ZERO;
            for p in 0..inner {
                acc += f(l[i * inner + p]) * f(r[p * cols + j]);
            }
            out[i * cols + j] = acc.value();
        }
    }
    out
}

/// A random `rows x cols` matrix of one of several shapes that exercise different pivot
/// patterns (full rank, low rank, sparse, zero / duplicated columns and rows, late pivots).
fn gj_random_matrix(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let full = rows.min(cols);
    match rng.below(7) {
        0 => rng.bytes(rows * cols),
        1 | 2 => {
            let rank = if full == 0 { 0 } else { rng.below(full + 1) };
            let l = rng.bytes(rows * rank);
            let r = rng.bytes(rank * cols);
            gf_mat_mul(&l, &r, rows, rank, cols)
        }
        3 => (0..rows * cols).map(|_| if rng.below(8) == 0 { rng.nonzero() } else { 0 }).collect(),
        4 => {
            let mut m = rng.bytes(rows * cols);
            for c in 0..cols {
                if rng.below(3) == 0 {
                    for r in 0..rows {
                        m[r * cols + c] = 0;
                    }
                }
            }
            m
        }
        5 => {
            let mut m = rng.bytes(rows * cols);
            if cols > 1 {
                for _ in 0..1 + rng.below(cols) {
                    let (src, dst, s) = (rng.below(cols), rng.below(cols), f(rng.byte()));
                    for r in 0..rows {
                        m[r * cols + dst] = (f(m[r * cols + src]) * s).value();
                    }
                }
            }
            if rows > 1 {
                for _ in 0..1 + rng.below(rows) {
                    let (src, dst) = (rng.below(rows), rng.below(rows));
                    for c in 0..cols {
                        m[dst * cols + c] = m[src * cols + c];
                    }
                }
            }
            m
        }
        _ => (0..rows * cols)
            .map(|idx| {
                let (r, c) = (idx / cols, idx % cols);
                if c + rows < r + cols || rng.below(4) == 0 { 0 } else { rng.byte() }
            })
            .collect(),
    }
}

/// Compare `gf_ct_right_nullspace_fixed_verified` with `Matrix::ct_right_nullspace_fixed`
/// (`decaps_core::ct_right_nullspace`) and check the Lean output independently. Returns the flag.
fn check_nullspace(bytes: &[u8], rows: usize, cols: usize, t: usize) -> u8 {
    let mat = Matrix::from_bytes(rows, cols, bytes).expect("matrix");
    let (rust_vecs, rust_flag) = mat.ct_right_nullspace_fixed(t);
    let (lean_vecs, lean_flag) = gf_ct_right_nullspace_fixed_verified(bytes, rows as u64, cols as u64, t as u64);
    let rust_bytes: Vec<Vec<u8>> = rust_vecs.iter().map(|v| fp_bytes(v)).collect();
    assert_eq!(lean_vecs, rust_bytes, "nullspace vectors differ ({rows}x{cols}, t={t})");
    assert_eq!(lean_flag, rust_flag, "nullspace flag differs ({rows}x{cols}, t={t})");
    let nullity = cols - mat.rank();
    assert_eq!(lean_flag, if t > 0 && nullity > 0 { 0xFF } else { 0x00 });
    for (s, w) in lean_vecs.iter().enumerate() {
        assert_eq!(w.len(), cols);
        let wf = fp_vec(w);
        for r in 0..rows {
            assert_eq!(dot_fp(mat.row(r), &wf), Fp::ZERO, "Y*w != 0 ({rows}x{cols}, slot {s})");
        }
        assert_eq!(w.iter().any(|&x| x != 0), s < nullity, "slot {s} fill vs nullity {nullity}");
    }
    rust_flag
}

/// `decaps_core::ct_solve_colmajor` on a copy of `a`.
fn rust_colmajor(a: &[u8], mp: usize, m: usize, k: usize) -> (Vec<u8>, u8) {
    let mut af = fp_vec(a);
    let mut x = vec![Fp::ZERO; k];
    let mut wf = vec![Fp::ZERO; solve_scratch_fp_len(mp, k)];
    let mut wu = vec![0u8; solve_scratch_u8_len(mp)];
    let ok = ct_solve_colmajor(&mut af, mp, m, k, &mut x, &mut wf, &mut wu);
    (fp_bytes(&x), ok)
}

/// `rows x cols` matrix whose entry `(i, j)` is `a[j * stride + i]` (a column-major block).
fn from_colmajor(a: &[u8], stride: usize, rows: usize, cols: usize) -> Matrix {
    Matrix::from_vec(rows, cols, (0..rows * cols).map(|idx| f(a[(idx % cols) * stride + idx / cols])).collect())
}

/// Compare `gf_ct_solve_colmajor_verified` with `decaps_core::ct_solve_colmajor`, then check
/// the statements of `gfCtSolveColmajor_correct` on all `mp` rows. Returns the flag.
fn check_colmajor(a: &[u8], mp: usize, m: usize, k: usize) -> u8 {
    let (rx, rok) = rust_colmajor(a, mp, m, k);
    let (lx, lok) = gf_ct_solve_colmajor_verified(a, mp as u64, m as u64, k as u64);
    assert_eq!((&lx, lok), (&rx, rok), "ct_solve_colmajor differs (mp={mp} m={m} k={k})");
    assert_eq!(lx.len(), k);
    let coef = from_colmajor(a, mp, mp, k);
    let aug = from_colmajor(a, mp, mp, k + 1);
    let full = coef.rank() == k;
    let consistent = aug.rank() == coef.rank();
    assert_eq!(lok == 0xFF, full && consistent, "flag semantics (mp={mp} m={m} k={k})");
    if lok == 0xFF {
        let xf = fp_vec(&lx);
        for i in 0..mp {
            assert_eq!(dot_fp(coef.row(i), &xf).value(), a[k * mp + i], "A x != b, row {i}");
        }
    }
    lok
}

/// Compare `gf_ct_solve_unique_verified` with `decaps_core::ct_solve_unique` and
/// `Matrix::ct_solve_unique` (`rows >= cols`), then check `gfCtSolveUnique_correct`.
fn check_solve(a: &[u8], b: &[u8], rows: usize, cols: usize) -> u8 {
    assert!(rows >= cols);
    let (lx, lok) = gf_ct_solve_unique_verified(a, b, rows as u64, cols as u64);
    let mut x = vec![Fp::ZERO; cols];
    let mut wf = vec![Fp::ZERO; solve_unique_scratch_fp_len(rows, cols)];
    let mut wu = vec![0u8; solve_scratch_u8_len(pad32(rows))];
    let ok = ct_solve_unique(&fp_vec(a), &fp_vec(b), rows, cols, &mut x, &mut wf, &mut wu);
    assert_eq!((&lx, lok), (&fp_bytes(&x), ok), "decaps_core::ct_solve_unique differs ({rows}x{cols})");
    let mat = Matrix::from_bytes(rows, cols, a).expect("matrix");
    let (mx, mok) = Matrix::ct_solve_unique(&mat, &fp_vec(b));
    assert_eq!((&lx, lok), (&fp_bytes(&mx), mok), "Matrix::ct_solve_unique differs ({rows}x{cols})");
    let mut aug_bytes = Vec::with_capacity(rows * (cols + 1));
    for r in 0..rows {
        aug_bytes.extend_from_slice(&a[r * cols..(r + 1) * cols]);
        aug_bytes.push(b[r]);
    }
    let aug = Matrix::from_bytes(rows, cols + 1, &aug_bytes).expect("matrix");
    let full_rank = mat.rank() == cols;
    let consistent = aug.rank() == mat.rank();
    assert_eq!(lok == 0xFF, full_rank && consistent, "solve flag semantics ({rows}x{cols})");
    if lok == 0xFF {
        let xf = fp_vec(&lx);
        assert!((0..rows).all(|r| dot_fp(mat.row(r), &xf).value() == b[r]));
    }
    lok
}

#[test]
fn test_ct_right_nullspace_fixed_random() {
    let mut rng = Rng(0x6A09_E667_F3BC_C908);
    let mut cases = 0usize;
    let mut flagged = 0usize;
    for &(rows, cols) in &[(0usize, 0usize), (0, 3), (3, 0), (1, 1), (1, 5), (5, 1)] {
        for t in 0..4 {
            check_nullspace(&rng.bytes(rows * cols), rows, cols, t);
            check_nullspace(&vec![0u8; rows * cols], rows, cols, t);
            cases += 2;
        }
    }
    for o in [2usize, 3, 10, 16, 17, 31, 32, 33, 52, 62, 64] {
        flagged += (check_nullspace(&vec![0u8; o * o], o, o, 3) == 0xFF) as usize;
        cases += 1;
    }
    for (o, reps) in [
        (2usize, 400usize),
        (3, 400),
        (4, 400),
        (5, 400),
        (7, 300),
        (10, 1000),
        (16, 300),
        (17, 300),
        (24, 150),
        (31, 80),
        (32, 80),
        (40, 60),
        (52, 50),
        (62, 50),
    ] {
        for _ in 0..reps {
            let t = rng.below(5);
            let m = gj_random_matrix(&mut rng, o, o);
            flagged += (check_nullspace(&m, o, o, t) == 0xFF) as usize;
            cases += 1;
        }
    }
    for _ in 0..1000 {
        let (rows, cols, t) = (1 + rng.below(20), 1 + rng.below(20), rng.below(6));
        let m = gj_random_matrix(&mut rng, rows, cols);
        flagged += (check_nullspace(&m, rows, cols, t) == 0xFF) as usize;
        cases += 1;
    }
    assert!(cases > 5_000 && flagged > 1_000 && cases - flagged > 1_000);
    eprintln!("ct_right_nullspace_fixed: {cases} random cases, {flagged} with flag 0xFF");
}

#[test]
fn test_ct_solve_colmajor_random() {
    let mut rng = Rng(0x636f_6c6d_616a_6f72);
    let mut cases = 0usize;
    let mut ok = 0usize;
    for (max_m, max_k, reps) in [(8usize, 4usize, 3000usize), (40, 12, 2000), (70, 30, 500), (130, 60, 80)] {
        for _ in 0..reps {
            let k = rng.below(max_k + 1);
            // Mostly overdetermined, sometimes square or underdetermined.
            let m = match rng.below(4) {
                0 => rng.below(max_m + 1),
                _ => k + rng.below(max_m + 1),
            };
            // Column stride: pad32(m) (as decapsulation uses) or another multiple of 8 >= m.
            let mp = match rng.below(3) {
                0 => m.div_ceil(8) * 8,
                1 => m.div_ceil(8) * 8 + 8 * rng.below(3),
                _ => pad32(m),
            };
            let a = gj_random_matrix(&mut rng, m, k);
            let b = match rng.below(3) {
                0 | 1 => {
                    let x0 = rng.bytes(k);
                    gf_mat_mul(&a, &x0, m, k, 1)
                }
                _ => rng.bytes(m),
            };
            let mut cm = vec![0u8; (k + 1) * mp];
            for i in 0..m {
                for j in 0..k {
                    cm[j * mp + i] = a[i * k + j];
                }
                cm[k * mp + i] = b[i];
            }
            // Occasionally fill the padding rows too: the solver treats all `mp` rows alike.
            if mp > m && rng.below(6) == 0 {
                for j in 0..=k {
                    for i in m..mp {
                        cm[j * mp + i] = rng.byte();
                    }
                }
            }
            ok += (check_colmajor(&cm, mp, m, k) == 0xFF) as usize;
            cases += 1;
        }
    }
    // Degenerate: no columns, no rows, all zero.
    for &(mp, k) in &[(0usize, 0usize), (8, 0), (0, 3), (8, 3), (32, 5)] {
        check_colmajor(&vec![0u8; (k + 1) * mp], mp, mp, k);
        cases += 1;
    }
    assert!(cases > 5_000 && ok > 1_000 && cases - ok > 1_000, "{cases} {ok}");
    eprintln!("ct_solve_colmajor: {cases} random cases, {ok} with flag 0xFF");
}

#[test]
fn test_ct_solve_unique_random() {
    let mut rng = Rng(0xBB67_AE85_84CA_A73B);
    let mut cases = 0usize;
    let mut ok = 0usize;
    for &(rows, cols) in &[(0usize, 0usize), (1, 0), (3, 0), (1, 1), (5, 1), (5, 5), (20, 10)] {
        check_solve(&vec![0u8; rows * cols], &vec![0u8; rows], rows, cols);
        check_solve(&vec![0u8; rows * cols], &rng.bytes(rows), rows, cols);
        cases += 2;
    }
    for (max_k, reps) in [(4usize, 2000usize), (12, 2000), (24, 600), (40, 150), (62, 60)] {
        for _ in 0..reps {
            let k = rng.below(max_k + 1);
            let rows = k + rng.below(2 * max_k + 1);
            let a = gj_random_matrix(&mut rng, rows, k);
            let b = match rng.below(3) {
                0 | 1 => {
                    let x0 = rng.bytes(k);
                    gf_mat_mul(&a, &x0, rows, k, 1)
                }
                _ => rng.bytes(rows),
            };
            ok += (check_solve(&a, &b, rows, k) == 0xFF) as usize;
            cases += 1;
        }
    }
    assert!(cases > 4_500 && ok > 1_000 && cases - ok > 1_000, "{cases} {ok}");
    eprintln!("ct_solve_unique: {cases} random cases, {ok} with flag 0xFF");
}

// ============================================================================
// Decapsulation, end to end (`decaps_core` against a pipeline of the Lean models)
// ============================================================================

/// `M_idx = [[L, P], [Q, R]]` (`n x n`, row-major) from the public key.
fn public_matrix(sk: &SecretKey, idx: usize) -> Vec<Fp> {
    let p = sk.params();
    let (o, v, n) = (p.o, p.v(), p.n);
    let pk = sk.public_key();
    let (mut l, mut pb, mut q) = (vec![Fp::ZERO; v * v], vec![Fp::ZERO; v * o], vec![Fp::ZERO; o * v]);
    expand_public_blocks(p, pk.pk_seed(), idx, &mut l, &mut pb, &mut q);
    let r_blk = pk.r_block_slice(idx);
    (0..n * n)
        .map(|e| {
            let (row, col) = (e / n, e % n);
            match (row < v, col < v) {
                (true, true) => l[row * v + col],
                (true, false) => pb[row * o + col - v],
                (false, true) => q[(row - v) * v + col],
                (false, false) => r_blk[(row - v) * o + col - v],
            }
        })
        .collect()
}

/// Step 1, computed directly: `Y[i, col] = T[i, v+col] + Σ_p T[i, p] S_R[p, col]` with
/// `T[i, j] = C[v+i, j] + Σ_p S_L[p, i] C[p, j]`.
fn project_y_ref(sk: &SecretKey, c: &[u8]) -> Vec<u8> {
    let p = sk.params();
    let (o, v, n) = (p.o, p.v(), p.n);
    let (s_l, s_r) = (sk.s_l(), sk.s_r());
    let mut t = vec![Fp::ZERO; o * n];
    for i in 0..o {
        for j in 0..n {
            let mut acc = f(c[(v + i) * n + j]);
            for r in 0..v {
                acc += s_l.get(r, i) * f(c[r * n + j]);
            }
            t[i * n + j] = acc;
        }
    }
    let mut y = vec![0u8; o * o];
    for i in 0..o {
        for col in 0..o {
            let mut acc = t[i * n + v + col];
            for r in 0..v {
                acc += t[i * n + r] * s_r.get(r, col);
            }
            y[i * o + col] = acc.value();
        }
    }
    y
}

/// Result of [`lean_decaps`]: the output key, the fault flag, and whether the FO decision
/// accepted (`(pre1 & fo1) | (pre2 & fo2) = 0xFF`).
struct LeanDecaps {
    ss: [u8; 32],
    fault: bool,
    accepted: bool,
}

/// Decapsulation of `ct_bytes` assembled from the Lean models (`ct_project_y_verified`, both
/// `gf_ct_right_nullspace_fixed_verified`, both `gf_ct_solve_colmajor_verified`, the FO checks
/// via `ct_eq_slice_verified`, `fo_decide_verified`, `ct_select_verified`, `fo_output_verified`).
/// The kernel lifts, the system construction, `Σ r_i M_i` and the SHAKE256 expansions are test
/// code. Each Lean intermediate is also compared with `bivine-kem`.
fn lean_decaps(sk: &SecretKey, ct_bytes: &[u8], s_rej: &[u8; REJ_SEED_BYTES], faults: CoreFaults, tok: u8) -> LeanDecaps {
    let p = sk.params();
    let (o, v, n, k, re) = (p.o, p.v(), p.n, p.k, p.r_e);
    let t = p.kernel_vecs_for_solve();
    let (s_l, s_r) = (sk.s_l(), sk.s_r());

    // Step 1: Y = (S_L^T C_top + C_bot) [S_R; I_o].
    let sl_t: Vec<u8> = (0..o * v).map(|idx| s_l.get(idx % v, idx / v).value()).collect();
    let y = ct_project_y_verified(&sl_t, ct_bytes, s_r.to_bytes(), o as u64, v as u64);
    assert_eq!(y, project_y_ref(sk, ct_bytes), "ct_project_y differs ({})", p.name);
    let yt: Vec<u8> = (0..o * o).map(|idx| y[(idx % o) * o + idx / o]).collect();

    // Step 2: t kernel vectors of Y and of Y^T, lifted to x_j = [S_R w_j; w_j], y_j = [S_L z_j; z_j].
    check_nullspace(&y, o, o, t);
    check_nullspace(&yt, o, o, t);
    let (ns_r, hk_r) = gf_ct_right_nullspace_fixed_verified(&y, o as u64, o as u64, t as u64);
    let (ns_l, hk_l) = gf_ct_right_nullspace_fixed_verified(&yt, o as u64, o as u64, t as u64);
    let lift = |s: &Matrix, w: &[u8]| -> Vec<Fp> {
        let wf = fp_vec(w);
        let mut x: Vec<Fp> = (0..v).map(|r| dot_fp(s.row(r), &wf)).collect();
        x.extend_from_slice(&wf);
        x
    };
    let xs: Vec<Vec<Fp>> = ns_r.iter().map(|w| lift(s_r, w)).collect();
    let ys: Vec<Vec<Fp>> = ns_l.iter().map(|z| lift(s_l, z)).collect();

    // Step 3: the column-major systems (stride pad32(3n)). Column i < K holds [M_i x_j]_j and
    // [y_j^T M_i]_j, column K the right-hand sides [C x_j]_j and [y_j^T C]_j.
    let mp = system_stride(p);
    let tn = t * n;
    let ms: Vec<Vec<Fp>> = (0..k).map(|idx| public_matrix(sk, idx)).collect();
    let cf = fp_vec(ct_bytes);
    let mut a_r = vec![0u8; (k + 1) * mp];
    let mut a_l = vec![0u8; (k + 1) * mp];
    for col in 0..=k {
        let m = if col < k { &ms[col] } else { &cf };
        for j in 0..t {
            for e in 0..n {
                a_r[col * mp + j * n + e] = dot_fp(&m[e * n..(e + 1) * n], &xs[j]).value();
                let mut acc = Fp::ZERO;
                for row in 0..n {
                    acc += ys[j][row] * m[row * n + e];
                }
                a_l[col * mp + j * n + e] = acc.value();
            }
        }
    }

    // Step 4: the two solves.
    let (r1, ok1) = gf_ct_solve_colmajor_verified(&a_r, mp as u64, tn as u64, k as u64);
    let (r2, ok2) = gf_ct_solve_colmajor_verified(&a_l, mp as u64, tn as u64, k as u64);
    assert_eq!((r1.clone(), ok1), rust_colmajor(&a_r, mp, tn, k), "right solve differs");
    assert_eq!((r2.clone(), ok2), rust_colmajor(&a_l, mp, tn, k), "left solve differs");

    // Steps 5-6: e_hat = C - Σ r_i M_i against E' = U' V'^T (checks A and B compare the same
    // entries; `fo_a_loop_abort` skips check A of branch 1, leaving its diff 0 and count 0).
    let verify = |r: &[u8], abort_a: bool| -> (u8, u8, usize, usize) {
        let mut ehat = cf.clone();
        for (i, m) in ms.iter().enumerate() {
            for e in 0..n * n {
                ehat[e] -= f(r[i]) * m[e];
            }
        }
        let mut xof = domain::shake256(domain::E, p.id);
        xof.update(sk.pk_hash());
        xof.update(r);
        let (mut u, mut w) = (vec![Fp::ZERO; n * re], vec![Fp::ZERO; n * re]);
        xof.squeeze_fp(&mut u);
        xof.squeeze_fp(&mut w);
        let e_prime: Vec<u8> = (0..n * n)
            .map(|e| dot_fp(&u[(e / n) * re..(e / n + 1) * re], &w[(e % n) * re..(e % n + 1) * re]).value())
            .collect();
        let ok = ct_eq_slice_verified(fp_bytes(&ehat), &e_prime);
        if abort_a { (ct_zero_mask_verified(0), ok, 0, n) } else { (ok, ok, n, n) }
    };
    let (fo1, fo1b, c1a, c1b) = verify(&r1, faults.fo_a_loop_abort);
    let (fo2, fo2b, c2a, c2b) = verify(&r2, false);

    // Step 7: decision; Step 8: r_hat selection, hashing and output.
    let (pre1, pre2) = (hk_r & ok1, hk_l & ok2);
    let (ok1_sel, (any_ok, (nany, (fm, fm2)))) = fo_decide_verified(
        pre1, pre2, pre1, pre2, fo1, fo1b, fo2, fo2b, c1a, c1b, c2a, c2b, n, tok,
        faults.fo_b_post_flip, faults.pre_b_flip, faults.any_flip,
    );
    let r_sel: Vec<u8> = (0..k).map(|i| ct_select_verified(r1[i], r2[i], ok1_sel)).collect();
    let mut xof = domain::shake256(domain::SS, p.id);
    xof.update(sk.pk_hash());
    xof.update(&r_sel);
    xof.update(ct_bytes);
    let ss_ok = xof.squeeze_32();
    let ss_rej = domain::shake256_32(domain::REJ, p.id, &[sk.pk_hash(), s_rej, ct_bytes]);
    let (ss, fault) = fo_output_verified(ss_ok, ss_rej, any_ok, nany, fm, fm2, faults.sel_flip);
    LeanDecaps { ss: ss.try_into().expect("32 bytes"), fault, accepted: (pre1 & fo1) | (pre2 & fo2) == 0xFF }
}

/// `decaps_core::decaps_core` with the streaming public passes and the given `s_rej`.
fn rust_decaps_core(sk: &SecretKey, ct_bytes: &[u8], s_rej: &[u8; REJ_SEED_BYTES], faults: CoreFaults, tok: u8) -> ([u8; 32], bool) {
    let p = sk.params();
    let pk = sk.public_key();
    let r_blocks: Vec<Fp> = (0..p.k).flat_map(|i| pk.r_block_slice(i).iter().copied()).collect();
    let passes = StreamPasses { params: p, pk_seed: pk.pk_seed(), r_blocks: &r_blocks };
    let view = SkView { params: p, s_l: sk.s_l().data(), s_r: sk.s_r().data(), s_rej, pk_hash: sk.pk_hash() };
    let mut fp = vec![Fp::ZERO; decaps_core::core_scratch_fp_len(p)];
    let mut u8s = vec![0u8; decaps_core::core_scratch_u8_len(p)];
    let res = decaps_core::decaps_core(&view, ct_bytes, &passes, &mut fp, &mut u8s, faults, tok);
    (res.ss, res.fault)
}

fn hooks(bits: u8) -> CoreFaults {
    CoreFaults {
        fo_a_loop_abort: false,
        fo_b_post_flip: bits & 1 != 0,
        pre_b_flip: bits & 2 != 0,
        any_flip: bits & 4 != 0,
        sel_flip: bits & 8 != 0,
    }
}

/// Run one ciphertext through both pipelines under no fault, `tok_bad`, and each fault hook.
/// For an honest ciphertext (`honest_ss`), the fault-free run must accept and return the key.
/// Returns the number of runs.
fn run_decaps_case(sk: &SecretKey, ct_bytes: &[u8], honest_ss: Option<&[u8; 32]>, rng: &mut Rng) -> usize {
    let mut s_rej = [0u8; REJ_SEED_BYTES];
    s_rej.iter_mut().for_each(|b| *b = rng.byte());
    let abort = CoreFaults { fo_a_loop_abort: true, ..CoreFaults::default() };
    let settings = [
        (CoreFaults::default(), 0u8),
        (CoreFaults::default(), 0xFF),
        (abort, 0),
        (hooks(1), 0),
        (hooks(2), 0),
        (hooks(4), 0),
        (hooks(8), 0),
        (hooks(rng.byte() & 15), 0),
    ];
    for (i, &(faults, tok)) in settings.iter().enumerate() {
        let lean = lean_decaps(sk, ct_bytes, &s_rej, faults, tok);
        assert_eq!((lean.ss, lean.fault), rust_decaps_core(sk, ct_bytes, &s_rej, faults, tok), "decaps_core differs (setting {i})");
        if let (Some(want), 0) = (honest_ss, i) {
            assert!(lean.accepted && !lean.fault, "honest ciphertext rejected");
            assert_eq!(&lean.ss, want, "honest decapsulation must return the encapsulated key");
        }
    }
    settings.len()
}

#[test]
fn test_decapsulation_end_to_end() {
    let mut rng = Rng(0x3C6E_F372_FE94_F82B);
    let mut runs = 0usize;
    for round in 0..24usize {
        let params = Params::TOY;
        let mut seed = [0u8; KEYGEN_SEED_BYTES];
        let mut m = [0u8; ENCAPS_SEED_BYTES];
        seed.iter_mut().for_each(|b| *b = rng.byte());
        m.iter_mut().for_each(|b| *b = rng.byte());
        let (pk, sk) = keygen_deterministic(params, &seed);
        let (ct, ss_enc) = encaps_deterministic(&pk, &m);
        assert_eq!(decaps(&sk, &ct).as_bytes(), ss_enc.as_bytes());
        let c = ct.c.to_bytes();
        runs += run_decaps_case(&sk, &c, Some(ss_enc.as_bytes()), &mut rng);
        // Tampered ciphertexts: one entry changed, and (every 4th round) uniformly random.
        let mut bad = c.clone();
        let i = rng.below(bad.len());
        bad[i] ^= rng.nonzero();
        runs += run_decaps_case(&sk, &bad, None, &mut rng);
        if round % 4 == 0 {
            let rnd = rng.bytes(c.len());
            runs += run_decaps_case(&sk, &rnd, None, &mut rng);
        }
    }
    // BiVine-KEM-128: the real 62 x 62 kernels and the K = 101 systems on 3n rows.
    for s in 0..2u8 {
        let params = Params::BIVINE_128;
        let (pk, sk) = keygen_deterministic(params, &[0x11 ^ s; KEYGEN_SEED_BYTES]);
        let (ct, ss_enc) = encaps_deterministic(&pk, &[0x22 ^ s; ENCAPS_SEED_BYTES]);
        let c = ct.c.to_bytes();
        let s_rej = [0x33 ^ s; REJ_SEED_BYTES];
        let lean = lean_decaps(&sk, &c, &s_rej, CoreFaults::default(), 0);
        assert!(lean.accepted && !lean.fault);
        assert_eq!(&lean.ss, ss_enc.as_bytes());
        assert_eq!((lean.ss, lean.fault), rust_decaps_core(&sk, &c, &s_rej, CoreFaults::default(), 0));
        runs += 1;
    }
    eprintln!("decapsulation: {runs} Lean-pipeline runs agree with decaps_core");
}

// ============================================================================
// FO accept/reject decision of `decaps_core` (`fo_decide`, `fo_output`)
// ============================================================================

/// Compare `fo_decide_verified` with `bivine_kem::decaps_core::fo_decide`; returns the Rust result.
fn check_fo_decide(pre: [u8; 4], fo: [u8; 4], cnt: [usize; 4], n: usize, tok: u8, f: CoreFaults) -> FoDecision {
    let rust = fo_decide(pre[0], pre[1], pre[2], pre[3], fo[0], fo[1], fo[2], fo[3], cnt[0], cnt[1], cnt[2], cnt[3], n, tok, f);
    let (ok1, (any_ok, (nany, (fm, fm2)))) = fo_decide_verified(
        pre[0], pre[1], pre[2], pre[3], fo[0], fo[1], fo[2], fo[3], cnt[0], cnt[1], cnt[2], cnt[3], n, tok,
        f.fo_b_post_flip, f.pre_b_flip, f.any_flip,
    );
    let lean = FoDecision { ok1, any_ok, nany, fault_mask: fm, fault_mask2: fm2 };
    assert_eq!(lean, rust, "fo_decide differs: pre={pre:?} fo={fo:?} cnt={cnt:?} n={n} tok={tok}");
    rust
}

/// Compare `fo_output_verified` with `bivine_kem::decaps_core::fo_output`; returns `(ss, fault)`.
fn check_fo_output(ss_ok: &[u8; 32], ss_rej: &[u8; 32], d: &FoDecision, f: CoreFaults) -> ([u8; 32], bool) {
    let rust = fo_output(ss_ok, ss_rej, d, f);
    let (lean_ss, lean_fault) =
        fo_output_verified(ss_ok, ss_rej, d.any_ok, d.nany, d.fault_mask, d.fault_mask2, f.sel_flip);
    assert_eq!(lean_ss, rust.ss.to_vec(), "fo_output ss differs: {d:?}");
    assert_eq!(lean_fault, rust.fault, "fo_output fault differs: {d:?}");
    (rust.ss, rust.fault)
}

#[test]
fn test_fo_decision_refinement() {
    let mut rng = Rng(0x510E_527F_ADE6_82D1);
    let mut ss_ok = [0u8; 32];
    let mut ss_rej = [0u8; 32];
    ss_ok.iter_mut().for_each(|b| *b = rng.byte());
    ss_rej.iter_mut().for_each(|b| *b = rng.byte());
    let n = 30usize;

    // 1. Every mask input (2^8), counter pattern, tok_bad value and hook combination (2^4).
    let mut cases = 0usize;
    for bits in 0u16..256 {
        let m = |k: u16| if bits >> k & 1 == 1 { 0xFFu8 } else { 0x00 };
        let pre = [m(0), m(1), m(2), m(3)];
        let fo = [m(4), m(5), m(6), m(7)];
        for cnt in [[n, n, n, n], [0, n, n, n], [n, n, n, n + 1], [n, 7, n, n]] {
            for tok in [0x00u8, 0xFF, 0x01] {
                for h in 0u8..16 {
                    let f = hooks(h);
                    let d = check_fo_decide(pre, fo, cnt, n, tok, f);
                    let (ss, fault) = check_fo_output(&ss_ok, &ss_rej, &d, f);
                    cases += 1;
                    // Independent checks against the Lean theorems.
                    let honest = pre[0] == pre[2] && pre[1] == pre[3] && fo[0] == fo[1] && fo[2] == fo[3];
                    let accept = (pre[0] & fo[0]) | (pre[1] & fo[2]) == 0xFF;
                    if tok != 0 {
                        // foCombine_tokBad_rejects
                        assert_eq!((ss, fault), (ss_rej, true));
                    } else if honest && cnt == [n; 4] && h == 0 {
                        // foCombine_correct
                        assert_eq!((ss, fault), (if accept { ss_ok } else { ss_rej }, false));
                    } else if honest && cnt == [n; 4] && h.count_ones() == 1 {
                        // foCombine_hooks_detected
                        assert_eq!((ss, fault), (ss_rej, true));
                    }
                    if honest && !accept {
                        // foCombineF_single_fault_rejects / foCombineF_offcone_faults_reject
                        // (the hooks `fo_b_post_flip` and `pre_b_flip` lie outside the selector cone)
                        if h & 0b1100 == 0 || h.count_ones() == 1 {
                            assert_eq!(ss, ss_rej);
                        }
                    }
                }
            }
        }
    }

    // 2. Arbitrary (non-mask) bytes everywhere, random counters and hooks: bit-exact agreement.
    for _ in 0..200_000 {
        let r = rng.next_u64();
        let pre = [r as u8, (r >> 8) as u8, (r >> 16) as u8, (r >> 24) as u8];
        let fo = [(r >> 32) as u8, (r >> 40) as u8, (r >> 48) as u8, (r >> 56) as u8];
        let r2 = rng.next_u64();
        let pick = |k: u64| if (r2 >> k) & 3 == 0 { (r2 >> (k + 8)) as usize & 63 } else { n };
        let cnt = [pick(0), pick(2), pick(4), pick(6)];
        let tok = if (r2 >> 20) & 3 == 0 { (r2 >> 24) as u8 } else { 0 };
        let f = hooks((r2 >> 32) as u8 & 15);
        let d = check_fo_decide(pre, fo, cnt, n, tok, f);
        check_fo_output(&ss_ok, &ss_rej, &d, f);
        let r3 = rng.next_u64();
        let d2 = FoDecision {
            ok1: r3 as u8,
            any_ok: (r3 >> 8) as u8,
            nany: (r3 >> 16) as u8,
            fault_mask: if (r3 >> 24) & 1 == 0 { 0 } else { (r3 >> 32) as u8 },
            fault_mask2: if (r3 >> 25) & 1 == 0 { 0 } else { (r3 >> 40) as u8 },
        };
        check_fo_output(&ss_ok, &ss_rej, &d2, hooks((r3 >> 48) as u8 & 8));
        cases += 2;
    }
    // ss_ok and ss_rej one bit apart, and equal: the mux check sees no disagreement.
    let mut near = ss_rej;
    near[31] ^= 0x10;
    for (ok, rej) in [(near, ss_rej), (ss_rej, ss_rej)] {
        for a in [0x00u8, 0xFF, 0x0F, 0x10] {
            for f in [hooks(0), hooks(8)] {
                let d = FoDecision { ok1: a, any_ok: a, nany: !a, fault_mask: 0, fault_mask2: 0 };
                check_fo_output(&ok, &rej, &d, f);
                cases += 1;
            }
        }
    }
    eprintln!("fo_decide / fo_output: {cases} Rust vs Lean comparisons");
}
