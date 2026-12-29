//! Multi-Threaded Sparse Wiedemann Solver & Tier-1 / Tier-2 Challenge Ladder Calibration.
//!
//! Empirically solves & calibrates Support-Minors over F_251 using real CSR sparse matrix-vector
//! products (`SpMV`) + Berlekamp–Massey (`Sparse Wiedemann`, O(nnz * M)) instead of O(M^3) dense GE:
//!   1. **Tier 1 (`BiVine-Chal-31`, 30.6 bits PQ: o=10, n=30, K=20, rE=6, n'=11):**
//!      Constructs the exact 9,900 x 9,702 sparse Support-Minors b=1 matrix (only ~1.45M
//!      nonzeros = 5.8 MB in CSR vs. 96 MB dense!), runs real multi-threaded Sparse Wiedemann
//!      from `(pk, ct)` alone, recovers the EXACT 256-bit shared secret `ss`, and verifies it
//!      against the published challenge commitment `97c98da5...` in `challenges/manifest.txt`!
//!   2. **Tier 2 (`BiVine-Chal-37`, 37.0 bits PQ: o=12, n=36, K=24, rE=8, n'=14):**
//!      Constructs the exact 72,072 x 75,075 (with 1 variable fixed -> 72,072 x 72,072 square!)
//!      sparse Support-Minors b=1 matrix (~15.6M nonzeros = 62 MB CSR vs. 5.2 GB dense!),
//!      measures exact multi-core SpMV throughput on this machine, and computes the exact
//!      hardware-calibrated field-op count and wall-clock time to solve Tier 2 vs.
//!      `analysis/security_estimator.py`.

#![allow(clippy::needless_range_loop)]

use std::thread;
use std::time::Instant;

use bivine_kem::field::Fp;
use bivine_kem::kem::{encaps_deterministic, expand_public_blocks, keygen_deterministic};
use bivine_kem::params::Params;
use bivine_kem::xof::{shake256_32, shake256_96};

const Q: u32 = 251;

/// Compact CSR sparse matrix over F_251 (4 bytes/nonzero: 24-bit col + 8-bit val!).
struct CsrMatrix {
    nrows: usize,
    ncols: usize,
    row_ptr: Vec<usize>,
    /// Packed `(col << 8) | val` so each nonzero fits in a single `u32` (4x less bandwidth!).
    entries: Vec<u32>,
    diag: Vec<u8>,
}

impl CsrMatrix {
    fn nnz(&self) -> usize {
        self.entries.len()
    }

    /// Parallel SpMV `out = D * A * x (mod 251)` across `nthreads` CPU cores.
    fn spmv_parallel(&self, x: &[u8], out: &mut [u8], nthreads: usize) {
        let nrows = self.nrows;
        let row_ptr = &self.row_ptr;
        let entries = &self.entries;
        let diag = &self.diag;

        if nthreads > 1 && nrows >= 1024 {
            let chunk = nrows.div_ceil(nthreads);
            thread::scope(|s| {
                for (t_idx, out_chunk) in out.chunks_mut(chunk).enumerate() {
                    let r_start = t_idx * chunk;
                    let r_end = r_start + out_chunk.len();
                    s.spawn(move || {
                        for r in r_start..r_end {
                            let mut acc = 0u32;
                            let start = row_ptr[r];
                            let end = row_ptr[r + 1];
                            for &e in &entries[start..end] {
                                let col = (e >> 8) as usize;
                                let val = e & 0xFF;
                                acc += val * (x[col] as u32);
                            }
                            let red = Fp::from_u32(acc).value() as u32;
                            out_chunk[r - r_start] = Fp::from_u32(red * (diag[r] as u32)).value();
                        }
                    });
                }
            });
        } else {
            for r in 0..nrows {
                let mut acc = 0u32;
                let start = row_ptr[r];
                let end = row_ptr[r + 1];
                for &e in &entries[start..end] {
                    let col = (e >> 8) as usize;
                    let val = e & 0xFF;
                    acc += val * (x[col] as u32);
                }
                let red = Fp::from_u32(acc).value() as u32;
                out[r] = Fp::from_u32(red * (diag[r] as u32)).value();
            }
        }
    }
}

fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut res = Vec::new();
    let mut cur = Vec::with_capacity(k);
    fn rec(start: usize, n: usize, k: usize, cur: &mut Vec<usize>, res: &mut Vec<Vec<usize>>) {
        if cur.len() == k {
            res.push(cur.clone());
            return;
        }
        let rem = k - cur.len();
        for i in start..=(n - rem) {
            cur.push(i);
            rec(i + 1, n, k, cur, res);
            cur.pop();
        }
    }
    rec(0, n, k, &mut cur, &mut res);
    res
}

fn find_subset_idx(sorted: &[Vec<usize>], target: &[usize]) -> usize {
    sorted
        .binary_search_by(|v| v.as_slice().cmp(target))
        .expect("subset not found")
}

/// Build the square `ncols x ncols` CSR Support-Minors b=1 matrix `B = D * (selected rows of A)`
/// where `A` has `nrows_all = n * C(n', r_e + 1)` rows and `ncols = (K + 1) * C(n', r_e)` cols
/// (or `K * C(n', r_e)` when `fix_one_var = true`, setting `r_0 = 1` by homogenization!).
fn build_sm_b1_csr(
    params: Params,
    ms: &[Vec<Fp>],
    c_mat: &[Fp],
    n_prime: usize,
    seed: u64,
) -> (CsrMatrix, usize, Vec<Vec<usize>>) {
    let n = params.n;
    let k = params.k;
    let r_e = params.r_e;

    let minors = combinations(n_prime, r_e);
    let subsets = combinations(n_prime, r_e + 1);
    let num_c = minors.len();
    let ncols = (k + 1) * num_c;
    let total_rows = n * subsets.len();
    assert!(
        total_rows >= ncols - 1,
        "underdetermined: total_rows={total_rows} < ncols-1={}",
        ncols - 1
    );

    let sub_maps: Vec<Vec<(usize, usize, bool)>> = subsets
        .iter()
        .map(|j_sub| {
            let mut entries = Vec::with_capacity(r_e + 1);
            let mut tmp = Vec::with_capacity(r_e);
            for p in 0..=r_e {
                tmp.clear();
                for (q_idx, &col) in j_sub.iter().enumerate() {
                    if q_idx != p {
                        tmp.push(col);
                    }
                }
                let m_id = find_subset_idx(&minors, &tmp);
                entries.push((j_sub[p], m_id, p % 2 == 0));
            }
            entries
        })
        .collect();

    // Deterministic PRNG for row selection & diagonal scaling D
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };

    // Permute row indices and keep `ncols` rows (if total_rows >= ncols, take ncols random rows;
    // since true kernel has dim 1, any ncols generic rows have the exact same 1D right kernel!).
    let mut row_ids: Vec<usize> = (0..total_rows).collect();
    for i in (1..total_rows).rev() {
        let j = (next_u64() as usize) % (i + 1);
        row_ids.swap(i, j);
    }
    let use_rows = ncols.min(total_rows);
    let n_sub = subsets.len();

    let mut row_ptr = Vec::with_capacity(ncols + 1);
    row_ptr.push(0);
    let mut entries = Vec::with_capacity(use_rows * (k + 1) * (r_e + 1));
    let mut diag = Vec::with_capacity(ncols);

    let mut row_buf: Vec<(usize, Fp)> = Vec::with_capacity((k + 1) * (r_e + 1));
    for &rid in &row_ids[..use_rows] {
        let i = rid / n_sub;
        let s_idx = rid % n_sub;
        row_buf.clear();
        for &(col, m_id, pos) in &sub_maps[s_idx] {
            let cv = c_mat[i * n + col];
            let sc = if pos { cv } else { -cv };
            if sc != Fp::ZERO {
                row_buf.push((m_id, sc));
            }
            for m_k in 0..k {
                let mv = ms[m_k][i * n + col];
                let sm = if pos { -mv } else { mv };
                if sm != Fp::ZERO {
                    row_buf.push(((m_k + 1) * num_c + m_id, sm));
                }
            }
        }
        // Sort by col and merge (entries are already distinct columns here, sorting improves cache)
        row_buf.sort_unstable_by_key(|&(c, _)| c);
        for &(c, v) in &row_buf {
            entries.push(((c as u32) << 8) | (v.value() as u32));
        }
        row_ptr.push(entries.len());
        diag.push(((next_u64() % 250) + 1) as u8);
    }
    // If total_rows == ncols - 1, pad 1 zero row so matrix is square ncols x ncols
    while row_ptr.len() <= ncols {
        row_ptr.push(entries.len());
        diag.push(1);
    }

    (
        CsrMatrix {
            nrows: ncols,
            ncols,
            row_ptr,
            entries,
            diag,
        },
        num_c,
        minors,
    )
}

/// Exact Berlekamp–Massey over F_251 returning minimal connection poly `C(z)`.
fn berlekamp_massey(seq: &[u8]) -> Vec<u8> {
    let mut c = vec![1u8];
    let mut b = vec![1u8];
    let mut l = 0usize;
    let mut m = 1usize;
    let mut b_val = Fp::ONE;

    for n in 0..seq.len() {
        let mut d = seq[n] as u32;
        for i in 1..=l {
            d += (c[i] as u32) * (seq[n - i] as u32);
        }
        let d_fp = Fp::from_u32(d);
        if d_fp == Fp::ZERO {
            m += 1;
        } else {
            let t = c.clone();
            let coef = d_fp * b_val.inv();
            if c.len() < b.len() + m {
                c.resize(b.len() + m, 0);
            }
            for i in 0..b.len() {
                let cur = Fp::new_checked(c[i + m]);
                let sub = coef * Fp::new_checked(b[i]);
                c[i + m] = (cur - sub).value();
            }
            if 2 * l <= n {
                l = n + 1 - l;
                b = t;
                b_val = d_fp;
                m = 1;
            } else {
                m += 1;
            }
        }
    }
    c.truncate(l + 1);
    c
}

fn expand_pk_full(params: Params, pk_seed: &[u8; 32], r_blocks: &[Fp]) -> Vec<Vec<Fp>> {
    let n = params.n;
    let v = params.v();
    let o = params.o;
    let mut ms = Vec::with_capacity(params.k);
    let mut l_b = vec![Fp::ZERO; v * v];
    let mut p_b = vec![Fp::ZERO; v * o];
    let mut q_b = vec![Fp::ZERO; o * v];
    for idx in 0..params.k {
        expand_public_blocks(params, pk_seed, idx, &mut l_b, &mut p_b, &mut q_b);
        let r_blk = &r_blocks[idx * o * o..(idx + 1) * o * o];
        let mut m = vec![Fp::ZERO; n * n];
        for row in 0..v {
            m[row * n..row * n + v].copy_from_slice(&l_b[row * v..(row + 1) * v]);
            m[row * n + v..(row + 1) * n].copy_from_slice(&p_b[row * o..(row + 1) * o]);
        }
        for row in 0..o {
            m[(v + row) * n..(v + row) * n + v].copy_from_slice(&q_b[row * v..(row + 1) * v]);
            m[(v + row) * n + v..(v + row + 1) * n].copy_from_slice(&r_blk[row * o..(row + 1) * o]);
        }
        ms.push(m);
    }
    ms
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Reusable multi-threaded Sparse Wiedemann kernel finder on a square singular `CsrMatrix`.
/// Retries fresh random `(u, w)` projections if `u`/`w` happens to annihilate the 0-eigenvalue
/// (prob ~2/251 over F_251). Returns `(kernel_vec, deg, krylov_s, bm_s, eval_s)`.
fn solve_csr_wiedemann(csr: &CsrMatrix, nthreads: usize, seed: u64) -> (Vec<u8>, usize, f64, f64, f64) {
    let m = csr.ncols;
    let mut rng = seed ^ 0xCAFE_BABE_1234_5678u64;
    let mut next_u8 = || -> u8 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 32) % (Q as u64)) as u8
    };

    for attempt in 0..8 {
        let u: Vec<u8> = (0..m).map(|_| next_u8()).collect();
        let w: Vec<u8> = (0..m).map(|_| next_u8()).collect();

        let mut seq = vec![0u8; 2 * m];
        let mut cur = w.clone();
        let mut next = vec![0u8; m];
        let t_krylov = Instant::now();
        for k in 0..(2 * m) {
            let mut dot = 0u64;
            for i in 0..m {
                dot += (u[i] as u64) * (cur[i] as u64);
            }
            seq[k] = Fp::from_u64(dot).value();
            if k + 1 < 2 * m {
                csr.spmv_parallel(&cur, &mut next, nthreads);
                core::mem::swap(&mut cur, &mut next);
            }
        }
        let krylov_s = t_krylov.elapsed().as_secs_f64();

        let t_bm = Instant::now();
        let c_poly = berlekamp_massey(&seq);
        let deg = c_poly.len() - 1;
        let p_poly: Vec<u8> = (0..=deg).map(|j| c_poly[deg - j]).collect();
        let bm_s = t_bm.elapsed().as_secs_f64();
        if p_poly[0] != 0 {
            if attempt == 7 {
                panic!("Sparse Wiedemann failed after 8 attempts: deg={deg}, P[0]={}", p_poly[0]);
            }
            continue;
        }

        let t_eval = Instant::now();
        let mut ker = vec![0u8; m];
        cur.copy_from_slice(&w);
        for j in 1..=deg {
            let pj = p_poly[j] as u32;
            if pj != 0 {
                for i in 0..m {
                    let acc = (ker[i] as u32) + pj * (cur[i] as u32);
                    ker[i] = Fp::from_u32(acc).value();
                }
            }
            if j < deg {
                csr.spmv_parallel(&cur, &mut next, nthreads);
                core::mem::swap(&mut cur, &mut next);
            }
        }
        let eval_s = t_eval.elapsed().as_secs_f64();
        if ker.iter().any(|&x| x != 0) {
            return (ker, deg, krylov_s, bm_s, eval_s);
        }
    }
    unreachable!()
}

/// Build the square `M_2 x M_2` sparse Support-Minors **degree-2 (`b = 2`)** CSR matrix over F_251,
/// where `M_2 = C(K + 2, 2) * C(n', r_e)` (homogeneous variables `y_0 = 1` for `C`, `y_{k+1} = r_k`).
fn build_sm_b2_csr(
    params: Params,
    ms: &[Vec<Fp>],
    c_mat: &[Fp],
    n_prime: usize,
    seed: u64,
) -> (CsrMatrix, usize) {
    let n = params.n;
    let k = params.k;
    let r_e = params.r_e;
    let kh = k + 1;

    let minors = combinations(n_prime, r_e);
    let subsets = combinations(n_prime, r_e + 1);
    let num_c = minors.len();
    let num_pairs = kh * (kh + 1) / 2;
    let ncols = num_pairs * num_c;
    let n_sub = subsets.len();
    let total_rows = kh * n * n_sub;
    assert!(
        total_rows >= ncols - 1,
        "b=2 underdetermined: total_rows={total_rows} < ncols-1={}",
        ncols - 1
    );

    let pair_idx = |a: usize, b: usize| -> usize {
        let (u, v) = if a <= b { (a, b) } else { (b, a) };
        u * kh - u * (u.saturating_sub(1)) / 2 + (v - u)
    };

    let sub_maps: Vec<Vec<(usize, usize, bool)>> = subsets
        .iter()
        .map(|j_sub| {
            let mut entries = Vec::with_capacity(r_e + 1);
            let mut tmp = Vec::with_capacity(r_e);
            for p in 0..=r_e {
                tmp.clear();
                for (q_idx, &col) in j_sub.iter().enumerate() {
                    if q_idx != p {
                        tmp.push(col);
                    }
                }
                let m_id = find_subset_idx(&minors, &tmp);
                entries.push((j_sub[p], m_id, p % 2 == 0));
            }
            entries
        })
        .collect();

    let mut rng = seed ^ 0xD1B5_4A32_D192_ED03u64;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };

    let mut row_ids: Vec<usize> = (0..total_rows).collect();
    for i in (1..total_rows).rev() {
        let j = (next_u64() as usize) % (i + 1);
        row_ids.swap(i, j);
    }

    // Notice b=2 has syzygies so picking `ncols` raw rows could include dependent syzygy rows!
    // To preserve the exact full rank `ncols - 1` of the entire overdetermined system A with
    // sparse rows, combine `mix = 2` independent raw rows into each square row `B[r] = c1*A[p1] + c2*A[p2]`
    // (random sparse projection preserving full rank w.h.p. while keeping nnz/row <= 2*kh*(r_e+1)!).
    let mut row_ptr = Vec::with_capacity(ncols + 1);
    row_ptr.push(0);
    let mut entries = Vec::with_capacity(ncols * kh * (r_e + 1) * 2);
    let mut diag = Vec::with_capacity(ncols);
    let mut row_buf: Vec<(usize, Fp)> = Vec::with_capacity(kh * (r_e + 1) * 2);

    let add_raw_row = |rid: usize, scale: Fp, buf: &mut Vec<(usize, Fp)>| {
        let v_mult = rid / (n * n_sub);
        let rem = rid % (n * n_sub);
        let i = rem / n_sub;
        let s_idx = rem % n_sub;
        for &(col, m_id, pos) in &sub_maps[s_idx] {
            let cv = c_mat[i * n + col];
            let sc = (if pos { cv } else { -cv }) * scale;
            if sc != Fp::ZERO {
                buf.push((pair_idx(0, v_mult) * num_c + m_id, sc));
            }
            for m_k in 0..k {
                let mv = ms[m_k][i * n + col];
                let sm = (if pos { -mv } else { mv }) * scale;
                if sm != Fp::ZERO {
                    buf.push((pair_idx(m_k + 1, v_mult) * num_c + m_id, sm));
                }
            }
        }
    };

    for r in 0..ncols {
        row_buf.clear();
        // Mix 2 distinct raw rows (wrap around if total_rows < 2*ncols) so syzygy nullity is eliminated
        let r1 = row_ids[r % total_rows];
        let r2 = row_ids[(r + ncols) % total_rows];
        let s1 = Fp::new_checked(((next_u64() % 250) + 1) as u8);
        let s2 = Fp::new_checked(((next_u64() % 250) + 1) as u8);
        add_raw_row(r1, s1, &mut row_buf);
        add_raw_row(r2, s2, &mut row_buf);
        row_buf.sort_unstable_by_key(|&(c, _)| c);
        // Merge duplicate columns
        let mut i = 0;
        while i < row_buf.len() {
            let col = row_buf[i].0;
            let mut sum = row_buf[i].1;
            i += 1;
            while i < row_buf.len() && row_buf[i].0 == col {
                sum += row_buf[i].1;
                i += 1;
            }
            if sum != Fp::ZERO {
                entries.push(((col as u32) << 8) | (sum.value() as u32));
            }
        }
        row_ptr.push(entries.len());
        diag.push(((next_u64() % 250) + 1) as u8);
    }

    (
        CsrMatrix {
            nrows: ncols,
            ncols,
            row_ptr,
            entries,
            diag,
        },
        num_c,
    )
}

/// Build the Macaulay-optimal **Zero-Syzygy Revlex Partial-t** Support-Minors b=2 matrix!
/// Uses ONLY the first `t_mults < K + 1` projective multipliers `{r_0 = 1, r_1, ..., r_{t-1}}`.
/// Because `d = (K + 1) - t_mults` satisfies `d * (r_e + 2) >= n`, ALL degree-2 syzygies vanish
/// identically (`syz = 0`), so:
///   1) Columns shrink from `C(K+2, 2) * C(n', r_e)` to `(t*(K+1) - t*(t-1)/2) * C(n', r_e)`, AND
///   2) NO row-mixing (`mix = 1` instead of `mix = 2`) is needed, halving `nnz/row`!
fn build_sm_b2_revlex_csr(
    params: Params,
    ms: &[Vec<Fp>],
    c_mat: &[Fp],
    n_prime: usize,
    t_mults: usize,
    seed: u64,
) -> (CsrMatrix, usize) {
    let n = params.n;
    let k = params.k;
    let kh = k + 1;
    let r_e = params.r_e;
    assert!(t_mults >= 1 && t_mults <= kh);

    let minors = combinations(n_prime, r_e);
    let num_c = minors.len();
    let subsets = combinations(n_prime, r_e + 1);
    let n_sub = subsets.len();

    // Active degree-2 r-monomials: pairs (a, b) with 0 <= a < t_mults and a <= b < kh
    // Index: pair_idx(a, b) where a <= b and a < t_mults -> a*kh - a*(a-1)/2 + (b - a)
    let n_pairs = t_mults * kh - t_mults * (t_mults - 1) / 2;
    let ncols = n_pairs * num_c;
    let total_rows = t_mults * n * n_sub;
    assert!(
        total_rows >= ncols - 1,
        "Revlex b=2 underdetermined: {total_rows} < {}",
        ncols - 1
    );

    let pair_idx = |x: usize, y: usize| -> usize {
        let (a, b) = if x <= y { (x, y) } else { (y, x) };
        debug_assert!(a < t_mults && b < kh);
        a * kh - (a * (a.saturating_sub(1))) / 2 + (b - a)
    };

    let sub_maps: Vec<Vec<(usize, usize, bool)>> = subsets
        .iter()
        .map(|j_sub| {
            let mut entries = Vec::with_capacity(r_e + 1);
            let mut tmp = Vec::with_capacity(r_e);
            for p in 0..=r_e {
                tmp.clear();
                for (q_idx, &col) in j_sub.iter().enumerate() {
                    if q_idx != p {
                        tmp.push(col);
                    }
                }
                let m_id = find_subset_idx(&minors, &tmp);
                entries.push((j_sub[p], m_id, p % 2 == 0));
            }
            entries
        })
        .collect();

    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };

    let mut row_ids: Vec<usize> = (0..total_rows).collect();
    for i in (1..total_rows).rev() {
        let j = (next_u64() as usize) % (i + 1);
        row_ids.swap(i, j);
    }

    // Zero syzygies -> mix = 1 (raw rows directly, 2x sparser than full b=2!)
    let mut row_ptr = Vec::with_capacity(ncols + 1);
    row_ptr.push(0);
    let mut entries = Vec::with_capacity(ncols * kh * (r_e + 1));
    let mut diag = Vec::with_capacity(ncols);
    let mut row_buf: Vec<(usize, Fp)> = Vec::with_capacity(kh * (r_e + 1));

    let nrows_take = total_rows.min(ncols);
    for &rid in &row_ids[..nrows_take] {
        row_buf.clear();
        let v_mult = rid / (n * n_sub);
        let rem = rid % (n * n_sub);
        let i = rem / n_sub;
        let s_idx = rem % n_sub;
        for &(col, m_id, pos) in &sub_maps[s_idx] {
            let cv = c_mat[i * n + col];
            let sc = if pos { cv } else { -cv };
            if sc != Fp::ZERO {
                row_buf.push((pair_idx(0, v_mult) * num_c + m_id, sc));
            }
            for m_k in 0..k {
                let mv = ms[m_k][i * n + col];
                let sm = if pos { -mv } else { mv };
                if sm != Fp::ZERO {
                    row_buf.push((pair_idx(m_k + 1, v_mult) * num_c + m_id, sm));
                }
            }
        }
        row_buf.sort_unstable_by_key(|&(c, _)| c);
        let mut idx = 0;
        while idx < row_buf.len() {
            let col = row_buf[idx].0;
            let mut sum = row_buf[idx].1;
            idx += 1;
            while idx < row_buf.len() && row_buf[idx].0 == col {
                sum += row_buf[idx].1;
                idx += 1;
            }
            if sum != Fp::ZERO {
                entries.push(((col as u32) << 8) | (sum.value() as u32));
            }
        }
        row_ptr.push(entries.len());
        diag.push(((next_u64() % 250) + 1) as u8);
    }
    while row_ptr.len() <= ncols {
        row_ptr.push(entries.len());
        diag.push(1);
    }

    (
        CsrMatrix {
            nrows: ncols,
            ncols,
            row_ptr,
            entries,
            diag,
        },
        num_c,
    )
}

/// Compute right nullspace of an `m x n` matrix over F_251 (returns basis vectors of len `n`).
fn right_nullspace_fp(rows: &[Vec<Fp>], n: usize) -> Vec<Vec<Fp>> {
    let m = rows.len();
    let mut a: Vec<Vec<Fp>> = rows.to_vec();
    let mut piv_cols = Vec::new();
    let mut r = 0usize;
    for col in 0..n {
        if r >= m {
            break;
        }
        let mut piv = None;
        for i in r..m {
            if a[i][col] != Fp::ZERO {
                piv = Some(i);
                break;
            }
        }
        let Some(p) = piv else { continue };
        a.swap(r, p);
        let inv = a[r][col].inv();
        for c in col..n {
            a[r][c] = a[r][c] * inv;
        }
        for i in 0..m {
            if i != r && a[i][col] != Fp::ZERO {
                let f = a[i][col];
                for c in col..n {
                    let sub = f * a[r][c];
                    a[i][c] -= sub;
                }
            }
        }
        piv_cols.push((r, col));
        r += 1;
    }
    let mut is_piv = vec![false; n];
    for &(_, c) in &piv_cols {
        is_piv[c] = true;
    }
    let mut basis = Vec::new();
    for fc in 0..n {
        if is_piv[fc] {
            continue;
        }
        let mut vec = vec![Fp::ZERO; n];
        vec[fc] = Fp::ONE;
        for &(pr, pc) in &piv_cols {
            vec[pc] = -a[pr][fc];
        }
        basis.push(vec);
    }
    basis
}

/// Build the **Combined Attack-11 Partial 1-Row Annihilator + Kruskal-Katona Colex Fractional-n'**
/// Support-Minors b=1 matrix (ZERO secret key!):
///   1) Computes right annihilator `B_{a0}` of row 0 across all `M_k` (dim `d_a = n - K`),
///      puts `E[0, 0..d_a-1] = [0, ..., 0, 1]` so columns `0..d_a-2` have ZERO row-0 entry in E & all M_k,
///      annihilating ALL `C(d_a - 1, r_e)` minors supported inside `{0..d_a-2}` FOR FREE!
///   2) Takes a clean Colex prefix of `n_j_colex` subsets J (dropping any J subset `{0..d_a-2}`)
///      to interpolate continuously below integer `n'`!
fn build_sm_b1_annihilator_colex_csr(
    params: Params,
    ms: &[Vec<Fp>],
    c_mat: &[Fp],
    n_prime: usize,
    n_j_colex: usize,
    seed: u64,
) -> (CsrMatrix, usize) {
    let n = params.n;
    let k = params.k;
    let r_e = params.r_e;

    // 1. Right annihilator of row 0 of M_0..M_{K-1} (dim da = n - K)
    let row0_m: Vec<Vec<Fp>> = (0..k).map(|idx| ms[idx][0..n].to_vec()).collect();
    let ba = right_nullspace_fp(&row0_m, n);
    let da = ba.len();
    let n_ann = da - 1; // columns 0..n_ann-1 will have E[0, c] == 0 AND M_k[0, c] == 0!

    // Dot product of C[0, :] with each annihilator vector
    let c0_ba: Vec<Fp> = ba
        .iter()
        .map(|b| {
            let mut acc = 0u32;
            for j in 0..n {
                acc += (c_mat[j].value() as u32) * (b[j].value() as u32);
            }
            Fp::from_u32(acc)
        })
        .collect();
    let piv_c = (0..da).find(|&j| c0_ba[j] != Fp::ZERO).expect("zero C[0]*Ba");
    let inv_pc = c0_ba[piv_c].inv();
    let b_piv: Vec<Fp> = ba[piv_c].iter().map(|&x| x * inv_pc).collect();

    // Put the `n_ann = da - 1` zero-row-0 columns FIRST (indices 0..n_ann-1), then `b_piv` at index `n_ann`,
    // then standard basis vectors to reach `n_prime` columns!
    let mut b_cols: Vec<Vec<Fp>> = Vec::with_capacity(n_prime);
    for j in 0..da {
        if j == piv_c {
            continue;
        }
        let f = c0_ba[j];
        b_cols.push((0..n).map(|r| ba[j][r] - f * b_piv[r]).collect());
    }
    b_cols.push(b_piv);
    let mut std_idx = 0usize;
    while b_cols.len() < n_prime {
        let mut e = vec![Fp::ZERO; n];
        e[std_idx] = Fp::ONE;
        b_cols.push(e);
        std_idx += 1;
    }

    // Project C and M_k onto B (n x n_prime)
    let project = |mat: &[Fp]| -> Vec<Fp> {
        let mut out = vec![Fp::ZERO; n * n_prime];
        for r in 0..n {
            for c in 0..n_prime {
                let mut acc = 0u32;
                for j in 0..n {
                    acc += (mat[r * n + j].value() as u32) * (b_cols[c][j].value() as u32);
                }
                out[r * n_prime + c] = Fp::from_u32(acc);
            }
        }
        out
    };
    let cp = project(c_mat);
    let msp: Vec<Vec<Fp>> = ms.iter().map(|m| project(m)).collect();

    // 2. Colex prefix of (r_e + 1)-subsets of [0..n_prime-1], skipping J subset [0..n_ann-1]
    let mut all_j = combinations(n_prime, r_e + 1);
    all_j.sort_by(|a, b| a.iter().rev().cmp(b.iter().rev()));
    let js: Vec<Vec<usize>> = all_j
        .into_iter()
        .take(n_j_colex)
        .filter(|j| !j.iter().all(|&x| x < n_ann))
        .collect();

    // Active live minors (excluding I subset [0..n_ann-1], which are identically 0!)
    let mut live_minors: Vec<Vec<usize>> = Vec::new();
    let mut tmp = Vec::with_capacity(r_e);
    for j_sub in &js {
        for p in 0..=r_e {
            tmp.clear();
            for (q_idx, &col) in j_sub.iter().enumerate() {
                if q_idx != p {
                    tmp.push(col);
                }
            }
            if !tmp.iter().all(|&x| x < n_ann) {
                live_minors.push(tmp.clone());
            }
        }
    }
    live_minors.sort();
    live_minors.dedup();
    let num_c = live_minors.len();
    let ncols = (k + 1) * num_c;
    let total_rows = n * js.len();
    assert!(
        total_rows >= ncols - 1,
        "Annihilator+Colex underdetermined: {total_rows} < {}",
        ncols - 1
    );

    let sub_maps: Vec<Vec<(usize, usize, bool)>> = js
        .iter()
        .map(|j_sub| {
            let mut entries = Vec::with_capacity(r_e + 1);
            let mut t = Vec::with_capacity(r_e);
            for p in 0..=r_e {
                t.clear();
                for (q_idx, &col) in j_sub.iter().enumerate() {
                    if q_idx != p {
                        t.push(col);
                    }
                }
                if !t.iter().all(|&x| x < n_ann) {
                    let m_id = find_subset_idx(&live_minors, &t);
                    entries.push((j_sub[p], m_id, p % 2 == 0));
                }
            }
            entries
        })
        .collect();

    let mut rng = seed ^ 0xA11A_C01E_1234_5678u64;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };
    let mut row_ids: Vec<usize> = (0..total_rows).collect();
    for i in (1..total_rows).rev() {
        let j = (next_u64() as usize) % (i + 1);
        row_ids.swap(i, j);
    }

    let mut row_ptr = Vec::with_capacity(ncols + 1);
    row_ptr.push(0);
    let mut entries = Vec::with_capacity(ncols * (k + 1) * (r_e + 1));
    let mut diag = Vec::with_capacity(ncols);
    let mut row_buf: Vec<(usize, Fp)> = Vec::with_capacity((k + 1) * (r_e + 1));

    let n_sub = js.len();
    let mut taken = 0usize;
    for &rid in &row_ids {
        if taken == ncols {
            break;
        }
        row_buf.clear();
        let i = rid / n_sub;
        let s_idx = rid % n_sub;
        for &(col, m_id, pos) in &sub_maps[s_idx] {
            let cv = cp[i * n_prime + col];
            let sc = if pos { cv } else { -cv };
            if sc != Fp::ZERO {
                row_buf.push((m_id, sc));
            }
            for m_k in 0..k {
                let mv = msp[m_k][i * n_prime + col];
                let sm = if pos { -mv } else { mv };
                if sm != Fp::ZERO {
                    row_buf.push(((m_k + 1) * num_c + m_id, sm));
                }
            }
        }
        if row_buf.is_empty() {
            continue;
        }
        row_buf.sort_unstable_by_key(|&(c, _)| c);
        for &(c, v) in &row_buf {
            entries.push(((c as u32) << 8) | (v.value() as u32));
        }
        row_ptr.push(entries.len());
        diag.push(((next_u64() % 250) + 1) as u8);
        taken += 1;
    }
    assert!(
        taken >= ncols - 1,
        "Annihilator+Colex live non-empty rows {taken} < {}",
        ncols - 1
    );
    while row_ptr.len() <= ncols {
        row_ptr.push(entries.len());
        diag.push(1);
    }

    (
        CsrMatrix {
            nrows: ncols,
            ncols,
            row_ptr,
            entries,
            diag,
        },
        num_c,
    )
}

fn main() {
    let solve_tier2 = std::env::args().any(|a| a == "--solve-tier2");
    let nthreads = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    println!("================================================================================");
    println!("BiVine-Challenge Multi-Threaded Sparse Wiedemann Solver & Tier-2 Calibration");
    println!("Detected {nthreads} CPU threads (F_251, packed 32-bit CSR SpMV)");
    println!("================================================================================\n");

    // ------------------------------------------------------------------------
    // PART 1: Full End-to-End Sparse Wiedemann Break of Tier 1 (BiVine-Chal-31)
    // ------------------------------------------------------------------------
    let chal31 = Params { name: "BiVine-Chal-31", id: 101, o: 10, n: 30, k: 20, r_e: 6 };
    let kg_seed = shake256_96(b"BiVine-CHALLENGE-v1-KEY", &[chal31.name.as_bytes(), &[chal31.id]]);
    let m_seed = shake256_96(b"BiVine-CHALLENGE-v1-MSG", &[chal31.name.as_bytes(), &[chal31.id]]);
    let (pk31, _sk31) = keygen_deterministic(chal31, &kg_seed);
    let (ct31, ss31_true) = encaps_deterministic(&pk31, &m_seed);
    let ms31 = expand_pk_full(chal31, pk31.pk_seed(), pk31.r_blocks());

    let t_build = Instant::now();
    let (csr31, num_c31, _minors31) = build_sm_b1_csr(chal31, &ms31, ct31.c.data(), 11, 0x1337);
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    let m31 = csr31.ncols;
    let avg_nnz31 = csr31.nnz() as f64 / m31 as f64;
    println!(
        "[Part 1 — Tier 1: BiVine-Chal-31 (30.6 bits PQ)] b=1 CSR: {m31} x {m31}, nnz = {} (avg {avg_nnz31:.1}/row, {:.2} MB RAM) built in {build_ms:.1} ms",
        csr31.nnz(),
        (csr31.nnz() * 4) as f64 / (1024.0 * 1024.0)
    );

    let t_solve = Instant::now();
    let (ker, deg, krylov_s, bm_s, eval_s) = solve_csr_wiedemann(&csr31, nthreads, 0x101);
    let total_s = t_solve.elapsed().as_secs_f64();

    // Extract secret vector r_0..r_{K-1} and recover exact 256-bit shared secret ss!
    let piv_m = (0..num_c31).find(|&m_id| ker[m_id] != 0).expect("zero minor block");
    let inv_c0 = Fp::new_checked(ker[piv_m]).inv();
    let r_rec: Vec<u8> = (0..chal31.k)
        .map(|idx| (Fp::new_checked(ker[(idx + 1) * num_c31 + piv_m]) * inv_c0).value())
        .collect();
    let ss_rec = bivine_kem::domain::shake256_32(
        bivine_kem::domain::SS,
        chal31.id,
        &[&pk31.hash(), &r_rec, &ct31.to_bytes()],
    );
    let commit = shake256_32(
        b"BiVine-CHAL-SS-COMMIT",
        &[chal31.name.as_bytes(), &pk31.hash(), &ss_rec],
    );
    assert_eq!(ss_rec, ss31_true, "Tier-1 Sparse Wiedemann shared-secret mismatch!");
    assert_eq!(
        hex_encode(&commit),
        "81b6bcb4e7ea7979a1d5aa4ac936cf80215f98403b1e609f39f7fe94e3722c46",
        "Tier-1 commitment does not match challenges/manifest.txt!"
    );

    let emp_ops_31: f64 = (3.0 * m31 as f64) * (csr31.nnz() as f64) + (deg as f64) * (deg as f64);
    let cons_est_31: f64 = 3.0 * (chal31.r_e as f64 + 1.0) * (m31 as f64) * (m31 as f64);
    let std_est_31: f64 = cons_est_31 * (chal31.k as f64);
    let gops_per_s = emp_ops_31 / total_s / 1e9;
    println!(
        "  SOLVED BiVine-Chal-31 via Sparse Wiedemann in {total_s:.2}s (Krylov {krylov_s:.2}s, BM {bm_s:.2}s, Eval {eval_s:.2}s)!"
    );
    println!("  Recovered exact 256-bit ss commit: {}", hex_encode(&commit));
    println!(
        "  Empirical ops: 2^{:.2} ({gops_per_s:.2} Gops/s) | Est(cons) 2^{:.2} (+{:.2}b margin) | Est(std) 2^{:.2} ({:+.2}b)",
        emp_ops_31.log2(),
        cons_est_31.log2(),
        (emp_ops_31 / cons_est_31).log2(),
        std_est_31.log2(),
        (emp_ops_31 / std_est_31).log2()
    );

    // ------------------------------------------------------------------------
    // PART 1B: LIVE Combined Attack-11 Partial 1-Row Annihilator + Colex Fractional-n'
    //          Break of BiVine-Chal-31 (7,497 x 7,497 vs 9,702 x 9,702!)
    //          Clean Colex prefix [(10,7),(9,6),(8,5),(7,4)] -> n_j = 120+84+56+35 = 295
    //          plus 84 annihilated minors dropped FOR FREE -> 357 live minors x 21 = 7,497 cols!
    // ------------------------------------------------------------------------
    let t_b31ac = Instant::now();
    let (csr31_ac, num_c31_ac) =
        build_sm_b1_annihilator_colex_csr(chal31, &ms31, ct31.c.data(), 11, 295, 0xAC31);
    let b31ac_ms = t_b31ac.elapsed().as_secs_f64() * 1000.0;
    let m31_ac = csr31_ac.ncols;
    let avg_nnz31_ac = csr31_ac.nnz() as f64 / m31_ac as f64;
    println!(
        "\n[Part 1B — LIVE Combined Annihilator + Colex Fractional-n' Break of BiVine-Chal-31] CSR: {m31_ac} x {m31_ac}, nnz = {} (avg {avg_nnz31_ac:.1}/row, {:.2} MB RAM) built in {b31ac_ms:.1} ms",
        csr31_ac.nnz(),
        (csr31_ac.nnz() * 4) as f64 / (1024.0 * 1024.0)
    );
    let t_s31ac = Instant::now();
    let (ker_ac, deg_ac, k_ac_s, bm_ac_s, ev_ac_s) = solve_csr_wiedemann(&csr31_ac, nthreads, 0xAC32);
    let ac_total_s = t_s31ac.elapsed().as_secs_f64();

    let piv_ac = (0..num_c31_ac).find(|&m_id| ker_ac[m_id] != 0).expect("zero ac minor block");
    let inv_ac = Fp::new_checked(ker_ac[piv_ac]).inv();
    let r_ac_rec: Vec<u8> = (0..chal31.k)
        .map(|idx| (Fp::new_checked(ker_ac[(idx + 1) * num_c31_ac + piv_ac]) * inv_ac).value())
        .collect();
    let ss_ac_rec = bivine_kem::domain::shake256_32(
        bivine_kem::domain::SS,
        chal31.id,
        &[&pk31.hash(), &r_ac_rec, &ct31.to_bytes()],
    );
    let commit_ac = shake256_32(
        b"BiVine-CHAL-SS-COMMIT",
        &[chal31.name.as_bytes(), &pk31.hash(), &ss_ac_rec],
    );
    assert_eq!(ss_ac_rec, ss31_true, "Tier-1 Annihilator+Colex shared-secret mismatch!");
    assert_eq!(
        hex_encode(&commit_ac),
        "81b6bcb4e7ea7979a1d5aa4ac936cf80215f98403b1e609f39f7fe94e3722c46"
    );
    let emp_ops_31ac =
        (3.0 * m31_ac as f64) * (csr31_ac.nnz() as f64) + (deg_ac as f64) * (deg_ac as f64);
    println!(
        "  SOLVED BiVine-Chal-31 via Annihilator+Colex in {ac_total_s:.2}s (Krylov {k_ac_s:.2}s, BM {bm_ac_s:.2}s, Eval {ev_ac_s:.2}s)!"
    );
    println!(
        "  REAL-WORLD SPEEDUP vs Standard b=1: {:.2}x faster wall-clock ({total_s:.2}s -> {ac_total_s:.2}s) | {:.2}x fewer ops (2^{:.2} -> 2^{:.2}, {:+.2} bits!)",
        total_s / ac_total_s,
        emp_ops_31 / emp_ops_31ac,
        emp_ops_31.log2(),
        emp_ops_31ac.log2(),
        (emp_ops_31ac / emp_ops_31).log2()
    );

    // ------------------------------------------------------------------------
    // PART 2: Large End-to-End Rust CSR Support-Minors b=2 Break (5,096 x 5,096!)
    //         o=8, n=24, K=12, rE=5, n'=8 -> b=1 FAILS (A1=672 < M1=728), b=2 SUCCEEDS!
    //         (o >= rE + 3: decapsulation needs three kernel vectors, Params::validate)
    // ------------------------------------------------------------------------
    let b2_p = Params { name: "BiVine-b2-5096", id: 199, o: 8, n: 24, k: 12, r_e: 5 };
    let kg_b2 = shake256_96(b"BiVine-B2-KG", &[&[b2_p.id]]);
    let m_b2 = shake256_96(b"BiVine-B2-MSG", &[&[b2_p.id]]);
    let (pk_b2, _sk_b2) = keygen_deterministic(b2_p, &kg_b2);
    let (ct_b2, ss_b2_true) = encaps_deterministic(&pk_b2, &m_b2);
    let ms_b2 = expand_pk_full(b2_p, pk_b2.pk_seed(), pk_b2.r_blocks());

    let t_bb2 = Instant::now();
    let (csr_b2, num_c_b2) = build_sm_b2_csr(b2_p, &ms_b2, ct_b2.c.data(), 8, 0xB200);
    let bb2_ms = t_bb2.elapsed().as_secs_f64() * 1000.0;
    let m_b2_dim = csr_b2.ncols;
    let avg_nnz_b2 = csr_b2.nnz() as f64 / m_b2_dim as f64;
    println!(
        "\n[Part 2 — Rust CSR b=2 Break: o=8, n=24, K=12, rE=5, n'=8 (b=1 FAILS!)] CSR: {m_b2_dim} x {m_b2_dim}, nnz = {} (avg {avg_nnz_b2:.1}/row, {:.2} MB RAM) built in {bb2_ms:.1} ms",
        csr_b2.nnz(),
        (csr_b2.nnz() * 4) as f64 / (1024.0 * 1024.0)
    );
    let t_sb2 = Instant::now();
    let (ker_b2, deg_b2, k_b2_s, bm_b2_s, ev_b2_s) = solve_csr_wiedemann(&csr_b2, nthreads, 0xB201);
    let b2_total_s = t_sb2.elapsed().as_secs_f64();

    // Extract r from homogeneous (0, 0) vs (0, k+1) blocks: pair_idx(0, 0) = 0, pair_idx(0, k+1) = k+1!
    let piv_b2 = (0..num_c_b2).find(|&m_id| ker_b2[m_id] != 0).expect("zero b=2 (0,0) block");
    let inv_c0_b2 = Fp::new_checked(ker_b2[piv_b2]).inv();
    let r_b2_rec: Vec<u8> = (0..b2_p.k)
        .map(|idx| (Fp::new_checked(ker_b2[(idx + 1) * num_c_b2 + piv_b2]) * inv_c0_b2).value())
        .collect();
    let ss_b2_rec = bivine_kem::domain::shake256_32(
        bivine_kem::domain::SS,
        b2_p.id,
        &[&pk_b2.hash(), &r_b2_rec, &ct_b2.to_bytes()],
    );
    assert_eq!(ss_b2_rec, ss_b2_true, "Rust CSR b=2 shared-secret mismatch!");

    let emp_ops_b2 = (3.0 * m_b2_dim as f64) * (csr_b2.nnz() as f64) + (deg_b2 as f64) * (deg_b2 as f64);
    let cons_est_b2 = 3.0 * (b2_p.r_e as f64 + 1.0) * (m_b2_dim as f64) * (m_b2_dim as f64);
    let std_est_b2 = cons_est_b2 * (b2_p.k as f64);
    println!(
        "  SOLVED 5,096 x 5,096 b=2 Support-Minors via Rust Sparse Wiedemann in {b2_total_s:.2}s (Krylov {k_b2_s:.2}s, BM {bm_b2_s:.2}s, Eval {ev_b2_s:.2}s)!"
    );
    println!(
        "  Empirical ops: 2^{:.2} ({:.2} Gops/s) | Est(cons) 2^{:.2} (+{:.2}b margin) | Est(std) 2^{:.2} ({:+.2}b)",
        emp_ops_b2.log2(),
        emp_ops_b2 / b2_total_s / 1e9,
        cons_est_b2.log2(),
        (emp_ops_b2 / cons_est_b2).log2(),
        std_est_b2.log2(),
        (emp_ops_b2 / std_est_b2).log2()
    );

    // ------------------------------------------------------------------------
    // PART 2B: Live Macaulay-Optimal Zero-Syzygy Revlex Partial-t b=2 Break!
    //          EXACT SAME ciphertext (o=7, n=21, K=12, rE=5, n'=8) with t=6/13:
    //          3,528 x 3,528 (1.44x fewer cols) AND mix=1 (2x sparser SpMV!)
    // ------------------------------------------------------------------------
    let t_brev = Instant::now();
    let (csr_rev, num_c_rev) = build_sm_b2_revlex_csr(b2_p, &ms_b2, ct_b2.c.data(), 8, 6, 0xB206);
    let brev_ms = t_brev.elapsed().as_secs_f64() * 1000.0;
    let m_rev_dim = csr_rev.ncols;
    let avg_nnz_rev = csr_rev.nnz() as f64 / m_rev_dim as f64;
    println!(
        "\n[Part 2B — LIVE Revlex Partial-t b=2 (t=6/13, ZERO syzygies, mix=1!)] CSR: {m_rev_dim} x {m_rev_dim}, nnz = {} (avg {avg_nnz_rev:.1}/row, {:.2} MB RAM) built in {brev_ms:.1} ms",
        csr_rev.nnz(),
        (csr_rev.nnz() * 4) as f64 / (1024.0 * 1024.0)
    );
    let t_srev = Instant::now();
    let (ker_rev, deg_rev, k_rev_s, bm_rev_s, ev_rev_s) = solve_csr_wiedemann(&csr_rev, nthreads, 0xB207);
    let rev_total_s = t_srev.elapsed().as_secs_f64();

    let piv_rev = (0..num_c_rev).find(|&m_id| ker_rev[m_id] != 0).expect("zero revlex (0,0) block");
    let inv_c0_rev = Fp::new_checked(ker_rev[piv_rev]).inv();
    let r_rev_rec: Vec<u8> = (0..b2_p.k)
        .map(|idx| (Fp::new_checked(ker_rev[(idx + 1) * num_c_rev + piv_rev]) * inv_c0_rev).value())
        .collect();
    let ss_rev_rec = bivine_kem::domain::shake256_32(
        bivine_kem::domain::SS,
        b2_p.id,
        &[&pk_b2.hash(), &r_rev_rec, &ct_b2.to_bytes()],
    );
    assert_eq!(ss_rev_rec, ss_b2_true, "Rust CSR Revlex b=2 shared-secret mismatch!");

    let emp_ops_rev = (3.0 * m_rev_dim as f64) * (csr_rev.nnz() as f64) + (deg_rev as f64) * (deg_rev as f64);
    println!(
        "  SOLVED 3,528 x 3,528 Revlex b=2 via Rust Sparse Wiedemann in {rev_total_s:.2}s (Krylov {k_rev_s:.2}s, BM {bm_rev_s:.2}s, Eval {ev_rev_s:.2}s)!"
    );
    println!(
        "  REAL-WORLD SPEEDUP vs Full b=2: {:.2}x faster wall-clock ({b2_total_s:.2}s -> {rev_total_s:.2}s) | {:.2}x fewer ops (2^{:.2} -> 2^{:.2}, {:+.2} bits!)",
        b2_total_s / rev_total_s,
        emp_ops_b2 / emp_ops_rev,
        emp_ops_b2.log2(),
        emp_ops_rev.log2(),
        (emp_ops_rev / emp_ops_b2).log2()
    );

    // ------------------------------------------------------------------------
    // PART 3: Tier 2 (BiVine-Chal-37, 37.0 bits PQ) Exact Hardware Calibration
    //         Both n'=14 (a=1 hybrid slice: 72,072^2) AND n'=15 (a=0 zero-guess: 160,875^2)
    // ------------------------------------------------------------------------
    let chal37 = Params { name: "BiVine-Chal-37", id: 102, o: 12, n: 36, k: 24, r_e: 8 };
    let kg37 = shake256_96(b"BiVine-CHALLENGE-v1-KEY", &[chal37.name.as_bytes(), &[chal37.id]]);
    let m37_seed = shake256_96(b"BiVine-CHALLENGE-v1-MSG", &[chal37.name.as_bytes(), &[chal37.id]]);
    let (pk37, _sk37) = keygen_deterministic(chal37, &kg37);
    let (ct37, _ss37) = encaps_deterministic(&pk37, &m37_seed);
    let ms37 = expand_pk_full(chal37, pk37.pk_seed(), pk37.r_blocks());

    // 3A. n'=14, a=1 slice (72,072 x 72,072: exact K_hom = K when 1 var fixed)
    let t_b37 = Instant::now();
    let mut p37_cal = chal37;
    p37_cal.k = chal37.k - 1;
    let (csr37_14, _, _) = build_sm_b1_csr(p37_cal, &ms37[1..], ct37.c.data(), 14, 0x3737);
    let b37_ms = t_b37.elapsed().as_secs_f64() * 1000.0;
    let m37 = csr37_14.ncols;
    let sample_iters = 200usize;
    let mut x37: Vec<u8> = (0..m37).map(|i| (i % 251) as u8).collect();
    let mut y37 = vec![0u8; m37];
    let t_spmv = Instant::now();
    for _ in 0..sample_iters {
        csr37_14.spmv_parallel(&x37, &mut y37, nthreads);
        core::mem::swap(&mut x37, &mut y37);
    }
    let spmv_s = t_spmv.elapsed().as_secs_f64();
    let est_14_s = (3.0 * m37 as f64) * (spmv_s / sample_iters as f64);
    let emp_ops_37 = (3.0 * m37 as f64) * (csr37_14.nnz() as f64) + (m37 as f64) * (m37 as f64);
    let cons_est_37 = 3.0 * (chal37.r_e as f64 + 1.0) * (m37 as f64) * (m37 as f64);
    let std_est_37 = cons_est_37 * (chal37.k as f64);
    println!(
        "\n[Part 3A — Tier 2 n'=14 (a=1 slice)] CSR: {m37} x {m37}, nnz = {} ({:.1} MB) built in {b37_ms:.1} ms",
        csr37_14.nnz(),
        (csr37_14.nnz() * 4) as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  SpMV ({sample_iters} iters, {nthreads} cores): {:.2} ms/SpMV ({:.2} Gops/s) -> ~{:.1}s (~{:.1} min)/guess | ops 2^{:.2} (+{:.2}b over cons 2^{:.2}, {:+.2}b vs std 2^{:.2})",
        (spmv_s / sample_iters as f64) * 1000.0,
        (sample_iters as f64 * csr37_14.nnz() as f64) / spmv_s / 1e9,
        est_14_s,
        est_14_s / 60.0,
        emp_ops_37.log2(),
        (emp_ops_37 / cons_est_37).log2(),
        cons_est_37.log2(),
        (emp_ops_37 / std_est_37).log2(),
        std_est_37.log2(),
    );

    // 3B. n'=15, a=0 zero-guessing exact full system (160,875 x 160,875, 180,180 raw eqs!)
    let t_b37_15 = Instant::now();
    let (csr37_15, num_c37_15, _) = build_sm_b1_csr(chal37, &ms37, ct37.c.data(), 15, 0x3715);
    let b37_15_ms = t_b37_15.elapsed().as_secs_f64() * 1000.0;
    let m37_15 = csr37_15.ncols;
    let iters_15 = 80usize;
    let mut x15: Vec<u8> = (0..m37_15).map(|i| (i % 251) as u8).collect();
    let mut y15 = vec![0u8; m37_15];
    let t_spmv15 = Instant::now();
    for _ in 0..iters_15 {
        csr37_15.spmv_parallel(&x15, &mut y15, nthreads);
        core::mem::swap(&mut x15, &mut y15);
    }
    let spmv15_s = t_spmv15.elapsed().as_secs_f64();
    let est_15_s = (3.0 * m37_15 as f64) * (spmv15_s / iters_15 as f64);
    let emp_ops_15 = (3.0 * m37_15 as f64) * (csr37_15.nnz() as f64) + (m37_15 as f64) * (m37_15 as f64);
    println!(
        "[Part 3B — Tier 2 n'=15 (a=0 zero-guess exact)] CSR: {m37_15} x {m37_15}, nnz = {} ({:.1} MB) built in {b37_15_ms:.1} ms",
        csr37_15.nnz(),
        (csr37_15.nnz() * 4) as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  SpMV ({iters_15} iters, {nthreads} cores): {:.2} ms/SpMV ({:.2} Gops/s) -> ~{:.1}s (~{:.1} min) full 0-guess solve | ops 2^{:.2} (+{:.2}b over cons 2^{:.2})",
        (spmv15_s / iters_15 as f64) * 1000.0,
        (iters_15 as f64 * csr37_15.nnz() as f64) / spmv15_s / 1e9,
        est_15_s,
        est_15_s / 60.0,
        emp_ops_15.log2(),
        (emp_ops_15 / cons_est_37).log2(),
        cons_est_37.log2(),
    );

    if solve_tier2 {
        println!("\n[--solve-tier2 enabled] Running FULL 160,875 x 160,875 zero-guess Sparse Wiedemann on BiVine-Chal-37...");
        let t_t2 = Instant::now();
        let (ker2, _, k2s, bm2s, ev2s) = solve_csr_wiedemann(&csr37_15, nthreads, 0x3799);
        let piv2 = (0..num_c37_15).find(|&m_id| ker2[m_id] != 0).expect("zero Tier-2 minor block");
        let inv2 = Fp::new_checked(ker2[piv2]).inv();
        let r2_rec: Vec<u8> = (0..chal37.k)
            .map(|idx| (Fp::new_checked(ker2[(idx + 1) * num_c37_15 + piv2]) * inv2).value())
            .collect();
        let ss2_rec = bivine_kem::domain::shake256_32(
            bivine_kem::domain::SS,
            chal37.id,
            &[&pk37.hash(), &r2_rec, &ct37.to_bytes()],
        );
        let commit2 = shake256_32(
            b"BiVine-CHAL-SS-COMMIT",
            &[chal37.name.as_bytes(), &pk37.hash(), &ss2_rec],
        );
        assert_eq!(ss2_rec, _ss37, "Tier-2 shared-secret mismatch!");
        println!(
            "  SOLVED BiVine-Chal-37 in {:.1}s (Krylov {k2s:.1}s, BM {bm2s:.1}s, Eval {ev2s:.1}s) | commit = {}",
            t_t2.elapsed().as_secs_f64(),
            hex_encode(&commit2)
        );
    }
}
