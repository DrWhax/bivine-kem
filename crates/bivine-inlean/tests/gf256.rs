//! Rust <-> Lean (via `inlean`) differential tests of the `GF(2^8)` primitives in
//! `bivine_inlean::gf256` against an independent reference written here: schoolbook carry-less
//! multiplication followed by long-division reduction modulo `x^8 + x^4 + x^3 + x + 1`
//! (`0x11B`). The reference branches on its inputs; it is a test oracle, not constant time.

use bivine_inlean::{
    gf_add_verified, gf_clmul8_verified, gf_ct_right_nullspace_fixed_verified,
    gf_ct_solve_colmajor_verified, gf_ct_solve_unique_verified, gf_dot_slice_verified,
    gf_inv_verified, gf_isw_inv_and_nz3_verified, gf_isw_mul3_verified, gf_isw_refresh3_verified,
    gf_mul_verified, gf_nonzero_from_u64_verified, gf_reduce15_verified, gf_row_elim_verified,
    gf_xtime_verified,
};

const POLY: u16 = 0x11B;

/// Carry-less product of two bytes (degree <= 14).
fn clmul_ref(a: u8, b: u8) -> u16 {
    let mut acc = 0u16;
    for i in 0..8 {
        if (b >> i) & 1 == 1 {
            acc ^= (a as u16) << i;
        }
    }
    acc
}

/// Remainder of a polynomial of degree <= 14 modulo `0x11B`, by long division.
fn reduce_ref(mut p: u16) -> u8 {
    for deg in (8..15).rev() {
        if (p >> deg) & 1 == 1 {
            p ^= POLY << (deg - 8);
        }
    }
    assert!(p < 256);
    p as u8
}

fn mul_ref(a: u8, b: u8) -> u8 {
    reduce_ref(clmul_ref(a, b))
}

/// Inverse by exhaustive search (`0 -> 0`).
fn inv_ref(a: u8) -> u8 {
    (1..=255u8).find(|&b| mul_ref(a, b) == 1).unwrap_or(0)
}

fn dot_ref(row: &[u8], w: &[u8]) -> u8 {
    row.iter()
        .zip(w)
        .fold(0, |acc, (&x, &y)| acc ^ mul_ref(x, y))
}

/// Rank of a row-major `rows x cols` matrix by plain Gaussian elimination.
fn rank_ref(a: &[u8], rows: usize, cols: usize) -> usize {
    let mut m = a.to_vec();
    let mut r = 0;
    for c in 0..cols {
        let Some(p) = (r..rows).find(|&i| m[i * cols + c] != 0) else {
            continue;
        };
        for j in 0..cols {
            m.swap(r * cols + j, p * cols + j);
        }
        let inv = inv_ref(m[r * cols + c]);
        for j in 0..cols {
            m[r * cols + j] = mul_ref(m[r * cols + j], inv);
        }
        for i in 0..rows {
            let f = m[i * cols + c];
            if i != r && f != 0 {
                for j in 0..cols {
                    m[i * cols + j] ^= mul_ref(f, m[r * cols + j]);
                }
            }
        }
        r += 1;
    }
    r
}

/// Reference for `ct_right_nullspace_fixed` (branching): RREF taking as pivot of column `c` the
/// first unused row with a nonzero entry, rows left in place; then one vector per free column
/// `fc` (`1` at `fc`, the pivot rows' entries in column `fc` at the pivot columns, `-x = x`),
/// placed into the first `t` slots.
fn nullspace_ref(a: &[u8], rows: usize, cols: usize, t: usize) -> (Vec<Vec<u8>>, u8) {
    let mut m = a.to_vec();
    let mut row_used = vec![false; rows];
    let mut piv_row: Vec<Option<usize>> = vec![None; cols];
    for c in 0..cols {
        let Some(p) = (0..rows).find(|&i| !row_used[i] && m[i * cols + c] != 0) else {
            continue;
        };
        row_used[p] = true;
        piv_row[c] = Some(p);
        let inv = inv_ref(m[p * cols + c]);
        for j in 0..cols {
            m[p * cols + j] = mul_ref(m[p * cols + j], inv);
        }
        for i in 0..rows {
            if i != p {
                let f = m[i * cols + c];
                for j in 0..cols {
                    m[i * cols + j] ^= mul_ref(f, m[p * cols + j]);
                }
            }
        }
    }
    let mut out = vec![vec![0u8; cols]; t];
    let mut filled = 0;
    for fc in 0..cols {
        if piv_row[fc].is_none() && filled < t {
            let mut v = vec![0u8; cols];
            v[fc] = 1;
            for pc in 0..cols {
                if let Some(p) = piv_row[pc] {
                    v[pc] = m[p * cols + fc];
                }
            }
            out[filled] = v;
            filled += 1;
        }
    }
    (out, if filled > 0 { 0xFF } else { 0x00 })
}

/// Reference for `ct_solve_colmajor`, written with branches and no row moves (the same pivot
/// rule): `a` holds `k + 1` columns of `mp` rows (column `j` at `a[j*mp..]`, `b` in column `k`).
/// For each column `c`, the first row without a label whose entry in column `c` is nonzero gets
/// label `c`. Its entries in columns `c+1..=k` are scaled by the inverse of the pivot, and every
/// other row has `entry(row, c) * pivot row` added in those columns. Flag: every column found a
/// pivot and every unlabelled row has a zero right-hand side. `x[c]` is the right-hand side of
/// the row labelled `c` (0 if there is none).
fn solve_colmajor_ref(a: &[u8], mp: usize, k: usize) -> (Vec<u8>, u8) {
    let mut m = a[..(k + 1) * mp].to_vec();
    let at = |j: usize, i: usize| j * mp + i;
    let mut label = vec![None; mp];
    let mut full = true;
    for c in 0..k {
        let Some(p) = (0..mp).find(|&i| label[i].is_none() && m[at(c, i)] != 0) else {
            full = false;
            continue;
        };
        label[p] = Some(c);
        let inv = inv_ref(m[at(c, p)]);
        for j in c + 1..=k {
            m[at(j, p)] = mul_ref(m[at(j, p)], inv);
        }
        for i in (0..mp).filter(|&i| i != p) {
            let f = m[at(c, i)];
            for j in c + 1..=k {
                m[at(j, i)] ^= mul_ref(f, m[at(j, p)]);
            }
        }
    }
    let consistent = (0..mp).all(|i| label[i].is_some() || m[at(k, i)] == 0);
    let x = (0..k)
        .map(|c| (0..mp).find(|&i| label[i] == Some(c)).map_or(0, |i| m[at(k, i)]))
        .collect();
    (x, if full && consistent { 0xFF } else { 0x00 })
}

/// `ct_solve_unique` reference: the row-major `rows x cols` system copied column-major with
/// stride `pad32(rows)` (zero padding rows), then [`solve_colmajor_ref`].
fn solve_ref(a: &[u8], b: &[u8], rows: usize, cols: usize) -> (Vec<u8>, u8) {
    let mp = rows.div_ceil(32) * 32;
    let mut cm = vec![0u8; (cols + 1) * mp];
    for i in 0..rows {
        for j in 0..cols {
            cm[j * mp + i] = a.get(i * cols + j).copied().unwrap_or(0);
        }
        cm[cols * mp + i] = b.get(i).copied().unwrap_or(0);
    }
    solve_colmajor_ref(&cm, mp, cols)
}

/// SplitMix64 PRNG for reproducible random inputs.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn byte(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.byte()).collect()
    }
}

#[test]
fn test_gf256_fips197_vectors() {
    // FIPS-197 Section 4.2: {57} . {83} = {c1}, {57} . {13} = {fe}; Section 4.2.1: xtime chain.
    assert_eq!(gf_mul_verified(0x57, 0x83), 0xC1);
    assert_eq!(gf_mul_verified(0x83, 0x57), 0xC1);
    assert_eq!(gf_mul_verified(0x57, 0x13), 0xFE);
    assert_eq!(gf_xtime_verified(0x57), 0xAE);
    assert_eq!(gf_xtime_verified(0xAE), 0x47);
    assert_eq!(gf_xtime_verified(0x47), 0x8E);
    assert_eq!(gf_xtime_verified(0x8E), 0x07);
    assert_eq!(gf_add_verified(0x57, 0x83), 0xD4);
    // FIPS-197 Section 4.4 / Figure 7 (S-box input inverses): {53}^-1 = {ca}.
    assert_eq!(gf_inv_verified(0x53), 0xCA);
    assert_eq!(mul_ref(0x57, 0x83), 0xC1);
    assert_eq!(mul_ref(0x57, 0x13), 0xFE);
}

#[test]
fn test_gf256_all_65536_products_add_xtime() {
    for a in 0..=255u8 {
        assert_eq!(gf_xtime_verified(a), mul_ref(a, 2), "xtime({a:#04x})");
        for b in 0..=255u8 {
            assert_eq!(gf_mul_verified(a, b), mul_ref(a, b), "{a:#04x} * {b:#04x}");
            assert_eq!(gf_add_verified(a, b), a ^ b);
        }
    }
}

#[test]
fn test_gf256_inverse_of_every_byte() {
    assert_eq!(gf_inv_verified(0), 0);
    let mut seen = [false; 256];
    for a in 1..=255u8 {
        let inv = gf_inv_verified(a);
        assert_eq!(mul_ref(a, inv), 1, "inv({a:#04x}) = {inv:#04x}");
        // The inverse is the unique b with a * b = 1 (brute force).
        let unique: Vec<u8> = (1..=255u8).filter(|&b| mul_ref(a, b) == 1).collect();
        assert_eq!(unique, vec![inv]);
        assert!(!seen[inv as usize]);
        seen[inv as usize] = true;
    }
}

#[test]
fn test_gf256_row_elim_kernel() {
    let mut rng = Rng(0x6766_3235_3672_6f77);
    for trial in 0..2000 {
        let len = (rng.next_u64() % 80) as usize;
        let piv_len = match trial % 3 {
            0 => len,
            1 => len.saturating_sub((rng.next_u64() % 5) as usize),
            _ => len + (rng.next_u64() % 5) as usize,
        };
        let dst = rng.bytes(len);
        let piv = rng.bytes(piv_len);
        let f = rng.byte();
        let out = gf_row_elim_verified(&dst, f, &piv);
        let expect: Vec<u8> = (0..len)
            .map(|j| dst[j] ^ mul_ref(f, piv.get(j).copied().unwrap_or(0)))
            .collect();
        assert_eq!(out, expect);
        // Gauss–Jordan use: factor dst[c] / piv[c] clears column c.
        if len > 0 && piv_len >= len {
            let c = (rng.next_u64() % len as u64) as usize;
            if piv[c] != 0 {
                let factor = gf_mul_verified(dst[c], gf_inv_verified(piv[c]));
                assert_eq!(gf_row_elim_verified(&dst, factor, &piv)[c], 0);
            }
        }
    }
}

#[test]
fn test_gf256_dot_slice() {
    let mut rng = Rng(0x6766_646f_745f_736c);
    for _ in 0..2000 {
        let la = (rng.next_u64() % 70) as usize;
        let lb = (rng.next_u64() % 70) as usize;
        let (a, b) = (rng.bytes(la), rng.bytes(lb));
        let expect = a
            .iter()
            .zip(&b)
            .fold(0u8, |acc, (&x, &y)| acc ^ mul_ref(x, y));
        assert_eq!(gf_dot_slice_verified(&a, &b), expect);
    }
}

#[test]
fn test_gf256_isw_gadgets() {
    let mut rng = Rng(0x6973_775f_6766_3238);
    for _ in 0..20000 {
        let (a0, a1, a2) = (rng.byte(), rng.byte(), rng.byte());
        let (b0, b1, b2) = (rng.byte(), rng.byte(), rng.byte());
        let (r01, r02, r12) = (rng.byte(), rng.byte(), rng.byte());
        let (s0, (s1, s2)) = gf_isw_refresh3_verified(a0, a1, a2, r01, r02, r12);
        assert_eq!((s0, s1, s2), (a0 ^ r01 ^ r02, a1 ^ r12 ^ r01, a2 ^ r02 ^ r12));
        assert_eq!(s0 ^ s1 ^ s2, a0 ^ a1 ^ a2);

        let (d0, (d1, d2)) = gf_isw_mul3_verified(a0, a1, a2, b0, b1, b2, r01, r02, r12);
        let z01 = r01 ^ mul_ref(a0, b1) ^ mul_ref(a1, b0);
        let z02 = r02 ^ mul_ref(a0, b2) ^ mul_ref(a2, b0);
        let z12 = r12 ^ mul_ref(a1, b2) ^ mul_ref(a2, b1);
        assert_eq!(d0, mul_ref(a0, b0) ^ r01 ^ r02);
        assert_eq!(d1, mul_ref(a1, b1) ^ z01 ^ r12);
        assert_eq!(d2, mul_ref(a2, b2) ^ z02 ^ z12);
        assert_eq!(d0 ^ d1 ^ d2, mul_ref(a0 ^ a1 ^ a2, b0 ^ b1 ^ b2));
    }
    // 3-share inverse and nonzero indicator: the shares recombine to `x^254` and `x^255`.
    for _ in 0..3000 {
        let (x0, x1, x2) = (rng.byte(), rng.byte(), rng.byte());
        let x = x0 ^ x1 ^ x2;
        let r = rng.bytes(30);
        let ((i0, (i1, i2)), (n0, (n1, n2))) = gf_isw_inv_and_nz3_verified(x0, x1, x2, &r);
        assert_eq!(i0 ^ i1 ^ i2, inv_ref(x), "inv share sum, x = {x:#04x}");
        assert_eq!(n0 ^ n1 ^ n2, u8::from(x != 0), "nonzero share sum, x = {x:#04x}");
    }
}

#[test]
fn test_gf256_clmul8_reduce15_and_sampler() {
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            assert_eq!(gf_clmul8_verified(a, b), clmul_ref(a, b), "clmul8({a:#04x}, {b:#04x})");
        }
    }
    for x in 0..(1u16 << 15) {
        assert_eq!(gf_reduce15_verified(x), reduce_ref(x), "reduce15({x:#06x})");
    }
    let mut rng = Rng(0x6e7a_5f73_616d_706c);
    let edges = [0u64, 1, 254, 255, 256, 509, 510, 65535, u64::MAX, u64::MAX - 1, u64::MAX / 255 * 255];
    for x in edges.into_iter().chain((0..100_000).map(|_| rng.next_u64())) {
        assert_eq!(gf_nonzero_from_u64_verified(x) as u64, x % 255 + 1, "sampler({x:#x})");
    }
}

/// A random `rows x cols` matrix of rank at most `rank` (product of random factors), or
/// uniformly random when `rank >= min(rows, cols)`.
fn random_matrix(rng: &mut Rng, rows: usize, cols: usize, rank: usize) -> Vec<u8> {
    if rank >= rows.min(cols) {
        return rng.bytes(rows * cols);
    }
    let l = rng.bytes(rows * rank);
    let r = rng.bytes(rank * cols);
    let mut m = vec![0u8; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            m[i * cols + j] =
                (0..rank).fold(0, |acc, k| acc ^ mul_ref(l[i * rank + k], r[k * cols + j]));
        }
    }
    m
}

fn check_gf_nullspace(a: &[u8], rows: usize, cols: usize, t: usize) {
    let (vecs, flag) = gf_ct_right_nullspace_fixed_verified(a, rows as u64, cols as u64, t as u64);
    let (ref_vecs, ref_flag) = nullspace_ref(a, rows, cols, t);
    assert_eq!(vecs, ref_vecs, "nullspace vectors ({rows}x{cols}, t={t})");
    assert_eq!(flag, ref_flag, "nullspace flag ({rows}x{cols}, t={t})");
    let nullity = cols - rank_ref(a, rows, cols);
    assert_eq!(flag, if t > 0 && nullity > 0 { 0xFF } else { 0x00 });
    for (s, w) in vecs.iter().enumerate() {
        assert_eq!(w.len(), cols);
        for r in 0..rows {
            assert_eq!(
                dot_ref(&a[r * cols..(r + 1) * cols], w),
                0,
                "Y*w != 0 (slot {s})"
            );
        }
        assert_eq!(
            w.iter().any(|&x| x != 0),
            s < nullity,
            "slot {s} fill vs nullity {nullity}"
        );
    }
}

fn check_gf_solve(a: &[u8], b: &[u8], rows: usize, cols: usize) -> u8 {
    let (x, flag) = gf_ct_solve_unique_verified(a, b, rows as u64, cols as u64);
    // The column-major copy through `gf_ct_solve_colmajor_verified` gives the same result.
    let mp = rows.div_ceil(32) * 32;
    let mut cm = vec![0u8; (cols + 1) * mp];
    for i in 0..rows {
        for j in 0..cols {
            cm[j * mp + i] = a[i * cols + j];
        }
        cm[cols * mp + i] = b[i];
    }
    assert_eq!(
        gf_ct_solve_colmajor_verified(&cm, mp as u64, rows as u64, cols as u64),
        (x.clone(), flag)
    );
    let (ref_x, ref_flag) = solve_ref(a, b, rows, cols);
    assert_eq!(x, ref_x, "solution ({rows}x{cols})");
    assert_eq!(flag, ref_flag, "solve flag ({rows}x{cols})");
    let full_rank = rank_ref(a, rows, cols) == cols;
    let consistent = (0..rows).all(|r| dot_ref(&a[r * cols..(r + 1) * cols], &x) == b[r]);
    assert_eq!(
        flag == 0xFF,
        full_rank && consistent,
        "solve flag semantics ({rows}x{cols})"
    );
    flag
}

#[test]
fn test_gf256_ct_right_nullspace_fixed() {
    let mut rng = Rng(0x6766_6e75_6c6c_7370);
    for &(rows, cols) in &[(0usize, 0usize), (0, 3), (3, 0), (1, 1), (1, 5), (5, 1)] {
        for t in 0..4 {
            let m = rng.bytes(rows * cols);
            check_gf_nullspace(&m, rows, cols, t);
            check_gf_nullspace(&vec![0u8; rows * cols], rows, cols, t);
        }
    }
    let mut flagged = 0;
    for o in [2usize, 3, 7, 16, 17, 32, 33] {
        for _ in 0..6 {
            let rank = (rng.next_u64() as usize) % (o + 1);
            let m = random_matrix(&mut rng, o, o, rank);
            let t = 1 + (rng.next_u64() as usize) % 3;
            check_gf_nullspace(&m, o, o, t);
            flagged += usize::from(rank < o);
        }
        let (rows, cols) = (o, o + 1 + (rng.next_u64() as usize) % 4);
        check_gf_nullspace(&rng.bytes(rows * cols), rows, cols, 2);
    }
    assert!(flagged > 0);
}

#[test]
fn test_gf256_ct_solve_unique() {
    let mut rng = Rng(0x6766_736f_6c76_6531);
    let mut solved = 0;
    for &(rows, cols) in &[(0usize, 0usize), (2, 0), (0, 2), (1, 1), (3, 5), (5, 3)] {
        let a = rng.bytes(rows * cols);
        let b = rng.bytes(rows);
        check_gf_solve(&a, &b, rows, cols);
    }
    for k in [1usize, 2, 5, 16, 17, 32, 40] {
        for extra in [0usize, 1, 7] {
            let rows = k + extra;
            // Consistent system with a planted solution (full rank with high probability).
            let a = rng.bytes(rows * k);
            let x0 = rng.bytes(k);
            let b: Vec<u8> = (0..rows)
                .map(|r| dot_ref(&a[r * k..(r + 1) * k], &x0))
                .collect();
            if check_gf_solve(&a, &b, rows, k) == 0xFF {
                solved += 1;
                assert_eq!(
                    gf_ct_solve_unique_verified(&a, &b, rows as u64, k as u64).0,
                    x0
                );
            }
            // Random right-hand side (inconsistent when rows > k, with high probability).
            check_gf_solve(&a, &rng.bytes(rows), rows, k);
            // Rank-deficient matrix.
            let low = random_matrix(&mut rng, rows, k, k.saturating_sub(1));
            let b2: Vec<u8> = (0..rows)
                .map(|r| dot_ref(&low[r * k..(r + 1) * k], &x0))
                .collect();
            assert_eq!(check_gf_solve(&low, &b2, rows, k), 0x00);
        }
    }
    assert!(solved > 10);
}
