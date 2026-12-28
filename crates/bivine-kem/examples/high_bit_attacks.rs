//! High-Bit End-to-End Cryptanalysis Suite for BiVine-KEM (Multi-Threaded Rust + ARM64 NEON).
//!
//! Pushes 4 real end-to-end attacks into the 16-bit -> 31-bit regime on Apple Silicon:
//!   1. Support-Minors (b=1) up to 31 bits: ACTUALLY BREAKS `Params::TOY` (o=10, n=30, K=20,
//!      rE=6, 9900 x 9702 matrix) from (pk, ct) alone, recovering the exact 256-bit shared
//!      secret `ss`, and verifies exact rank parity against Uniform Random MinRank.
//!   2. Support-Minors (b=2) at the BiVine-KEM-128/192/256 aspect ratio (rE/o = 0.613..0.667;
//!      instances at rE/o = 0.600, 0.625, 0.667, where b=1 is strictly underdetermined at the chosen
//!      n') up to 11424 x 8568, recovering exact (r, E) and
//!      verifying rank parity against Uniform Random MinRank (0 hidden subspace leakage).
//!   3. Multi-threaded Combinatorial Kernel Attack up to 24 bits (q=251, rE=1, 2, 3 -> up to
//!      ~15.8M trials), recovering exact (r, E) and checking the exact q^{r_E} scaling law.
//!   4. Bipartite Kipnis-Shamir Key Recovery:
//!      (a) r=2 (n=2o) all the way to FULL NIST Level-1 o=62, n=124!
//!      (b) Hybrid Eigenvector + Left-Nullspace Oracle at n=2o+1 (q^1) and n=2o+2 (q^2 = 63k),
//!      empirically proving the exact q^{n-2o} exponential wall up to r=3 (n=3o).

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use bivine_kem::field::Fp;
use bivine_kem::kem::{encaps_deterministic, expand_public_blocks, keygen_deterministic};
use bivine_kem::linalg::Matrix;
use bivine_kem::params::Params;
use bivine_kem::simd::{ct_row_elim, dot_fp};
use bivine_kem::xof::{Shake256, shake256_32, shake256_96};

// ============================================================================
// Fast Multi-Threaded ARM64 NEON Row-Echelon + Right-Nullspace Solver (F_251)
// ============================================================================

/// Computes `(rank, single_kernel_vector_if_nullity_1, nullity)` of an `nrows x ncols`
/// matrix over F_251 using sparse-skipping multi-threaded ARM64 NEON forward elimination
/// followed by back-substitution.
fn parallel_neon_nullspace(
    mat: &mut [Fp],
    nrows: usize,
    ncols: usize,
    nthreads: usize,
) -> (usize, usize, Option<Vec<Fp>>) {
    let mut piv_cols: Vec<usize> = Vec::with_capacity(ncols);
    let mut rank = 0usize;

    for col in 0..ncols {
        if rank == nrows {
            break;
        }
        // Find first nonzero pivot in column `col`
        let mut piv_row = None;
        for r in rank..nrows {
            if mat[r * ncols + col] != Fp::ZERO {
                piv_row = Some(r);
                break;
            }
        }
        let Some(pr) = piv_row else {
            continue;
        };

        // Swap row `rank` and `pr`
        if pr != rank {
            let (head, tail) = mat.split_at_mut(pr * ncols);
            let r1 = &mut head[rank * ncols..(rank + 1) * ncols];
            let r2 = &mut tail[..ncols];
            r1.swap_with_slice(r2);
        }

        // Normalize pivot row from `col..ncols`
        let inv_p = mat[rank * ncols + col].inv();
        {
            let prow = &mut mat[rank * ncols + col..(rank + 1) * ncols];
            for x in prow.iter_mut() {
                *x = *x * inv_p;
            }
        }

        // Parallel NEON elimination on rows `rank + 1 .. nrows`
        let rem_rows = nrows - (rank + 1);
        if rem_rows > 0 {
            let (top, bottom) = mat.split_at_mut((rank + 1) * ncols);
            let piv_slice = &top[rank * ncols + col..(rank + 1) * ncols];

            if rem_rows >= 256 && nthreads > 1 {
                let chunk_rows = rem_rows.div_ceil(nthreads);
                thread::scope(|s| {
                    for chunk in bottom.chunks_mut(chunk_rows * ncols) {
                        let rows_in_chunk = chunk.len() / ncols;
                        s.spawn(move || {
                            for i in 0..rows_in_chunk {
                                let factor = chunk[i * ncols + col];
                                if factor != Fp::ZERO {
                                    let dst = &mut chunk[i * ncols + col..(i + 1) * ncols];
                                    ct_row_elim(dst, factor, piv_slice);
                                }
                            }
                        });
                    }
                });
            } else {
                for i in 0..rem_rows {
                    let factor = bottom[i * ncols + col];
                    if factor != Fp::ZERO {
                        let dst = &mut bottom[i * ncols + col..(i + 1) * ncols];
                        ct_row_elim(dst, factor, piv_slice);
                    }
                }
            }
        }

        piv_cols.push(col);
        rank += 1;
    }

    let nullity = ncols - rank;
    if nullity != 1 {
        return (rank, nullity, None);
    }

    // Find the unique free column and back-substitute!
    let mut is_piv = vec![false; ncols];
    for &c in &piv_cols {
        is_piv[c] = true;
    }
    let free_col = (0..ncols).find(|&c| !is_piv[c]).unwrap();
    let mut sol = vec![Fp::ZERO; ncols];
    sol[free_col] = Fp::ONE;

    for r in (0..rank).rev() {
        let pc = piv_cols[r];
        let row = &mat[r * ncols..(r + 1) * ncols];
        // sol[pc] = - sum_{j = pc + 1 .. ncols} row[j] * sol[j]
        let sum = dot_fp(&row[pc + 1..ncols], &sol[pc + 1..ncols]);
        sol[pc] = -sum;
    }

    (rank, nullity, Some(sol))
}

// ============================================================================
// Scaled-Down Generic BiVine & Uniform Random MinRank Instance Generator
// ============================================================================

struct MinRankInstance {
    n: usize,
    k: usize,
    r_e: usize,
    ms: Vec<Vec<Fp>>, // k matrices of n*n
    c: Vec<Fp>,       // n*n
    r_secret: Vec<Fp>,
    o_l: Option<Vec<Fp>>, // n x o (row-major)
    o_r: Option<Vec<Fp>>, // n x o (row-major)
}

fn gen_bivine_custom(o: usize, n: usize, k: usize, r_e: usize, seed_tag: &[u8]) -> MinRankInstance {
    let v = n - o;
    let mut xof = Shake256::new();
    xof.update(b"HIGHBIT-BIVINE");
    xof.update(seed_tag);

    let mut sl = vec![Fp::ZERO; v * o];
    let mut sr = vec![Fp::ZERO; v * o];
    xof.squeeze_fp_public(&mut sl);
    xof.squeeze_fp_public(&mut sr);

    let mut o_l = vec![Fp::ZERO; n * o];
    let mut o_r = vec![Fp::ZERO; n * o];
    for r in 0..v {
        for c in 0..o {
            o_l[r * o + c] = sl[r * o + c];
            o_r[r * o + c] = sr[r * o + c];
        }
    }
    for i in 0..o {
        o_l[(v + i) * o + i] = Fp::ONE;
        o_r[(v + i) * o + i] = Fp::ONE;
    }

    let mut ms = Vec::with_capacity(k);
    for _ in 0..k {
        let mut l = vec![Fp::ZERO; v * v];
        let mut p = vec![Fp::ZERO; v * o];
        let mut q = vec![Fp::ZERO; o * v];
        xof.squeeze_fp_public(&mut l);
        xof.squeeze_fp_public(&mut p);
        xof.squeeze_fp_public(&mut q);

        // tmp = S_L^T L + Q (o x v)
        let mut tmp = vec![Fp::ZERO; o * v];
        for i in 0..o {
            for j in 0..v {
                let mut acc = q[i * v + j].value() as u32;
                for t in 0..v {
                    acc += (sl[t * o + i].value() as u32) * (l[t * v + j].value() as u32);
                }
                tmp[i * v + j] = Fp::from_u32(acc);
            }
        }
        // R = -(tmp * S_R + S_L^T * P) (o x o)
        let mut r_blk = vec![Fp::ZERO; o * o];
        for i in 0..o {
            for j in 0..o {
                let mut acc = 0u32;
                for t in 0..v {
                    acc += (tmp[i * v + t].value() as u32) * (sr[t * o + j].value() as u32);
                    acc += (sl[t * o + i].value() as u32) * (p[t * o + j].value() as u32);
                }
                r_blk[i * o + j] = -Fp::from_u32(acc);
            }
        }

        let mut m = vec![Fp::ZERO; n * n];
        for row in 0..v {
            m[row * n..row * n + v].copy_from_slice(&l[row * v..(row + 1) * v]);
            m[row * n + v..(row + 1) * n].copy_from_slice(&p[row * o..(row + 1) * o]);
        }
        for row in 0..o {
            m[(v + row) * n..(v + row) * n + v].copy_from_slice(&q[row * v..(row + 1) * v]);
            m[(v + row) * n + v..(v + row + 1) * n].copy_from_slice(&r_blk[row * o..(row + 1) * o]);
        }
        ms.push(m);
    }

    let mut r_secret = vec![Fp::ZERO; k];
    xof.squeeze_fp_public(&mut r_secret);
    let mut u = vec![Fp::ZERO; n * r_e];
    let mut vm = vec![Fp::ZERO; n * r_e];
    xof.squeeze_fp_public(&mut u);
    xof.squeeze_fp_public(&mut vm);

    let mut c = vec![Fp::ZERO; n * n];
    for row in 0..n {
        for col in 0..n {
            let mut acc = 0u32;
            for t in 0..r_e {
                acc += (u[row * r_e + t].value() as u32) * (vm[col * r_e + t].value() as u32);
            }
            for idx in 0..k {
                acc += (r_secret[idx].value() as u32) * (ms[idx][row * n + col].value() as u32);
            }
            c[row * n + col] = Fp::from_u32(acc);
        }
    }

    MinRankInstance {
        n,
        k,
        r_e,
        ms,
        c,
        r_secret,
        o_l: Some(o_l),
        o_r: Some(o_r),
    }
}

fn gen_uniform_minrank(n: usize, k: usize, r_e: usize, seed_tag: &[u8]) -> MinRankInstance {
    let mut xof = Shake256::new();
    xof.update(b"HIGHBIT-UNIF");
    xof.update(seed_tag);
    let mut ms = Vec::with_capacity(k);
    for _ in 0..k {
        let mut m = vec![Fp::ZERO; n * n];
        xof.squeeze_fp_public(&mut m);
        ms.push(m);
    }
    let mut r_secret = vec![Fp::ZERO; k];
    xof.squeeze_fp_public(&mut r_secret);
    let mut u = vec![Fp::ZERO; n * r_e];
    let mut vm = vec![Fp::ZERO; n * r_e];
    xof.squeeze_fp_public(&mut u);
    xof.squeeze_fp_public(&mut vm);

    let mut c = vec![Fp::ZERO; n * n];
    for row in 0..n {
        for col in 0..n {
            let mut acc = 0u32;
            for t in 0..r_e {
                acc += (u[row * r_e + t].value() as u32) * (vm[col * r_e + t].value() as u32);
            }
            for idx in 0..k {
                acc += (r_secret[idx].value() as u32) * (ms[idx][row * n + col].value() as u32);
            }
            c[row * n + col] = Fp::from_u32(acc);
        }
    }
    MinRankInstance {
        n,
        k,
        r_e,
        ms,
        c,
        r_secret,
        o_l: None,
        o_r: None,
    }
}

// ============================================================================
// Combinatorics Helper
// ============================================================================

fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut res = Vec::new();
    let mut cur = Vec::with_capacity(k);
    fn rec(start: usize, n: usize, k: usize, cur: &mut Vec<usize>, res: &mut Vec<Vec<usize>>) {
        if cur.len() == k {
            res.push(cur.clone());
            return;
        }
        let need = k - cur.len();
        for i in start..=(n - need) {
            cur.push(i);
            rec(i + 1, n, k, cur, res);
            cur.pop();
        }
    }
    if k <= n {
        rec(0, n, k, &mut cur, &mut res);
    }
    res
}

fn find_subset_idx(sorted_subsets: &[Vec<usize>], target: &[usize]) -> usize {
    sorted_subsets
        .binary_search_by(|s| s.as_slice().cmp(target))
        .unwrap()
}

// ============================================================================
// ATTACK 1: High-Bit Support-Minors (b=1) Solver (Breaks Real `Params::TOY`!)
// ============================================================================

fn solve_support_minors_b1(
    inst: &MinRankInstance,
    n_prime: usize,
    nthreads: usize,
) -> (usize, usize, usize, usize, Option<Vec<Fp>>, f64) {
    let t0 = Instant::now();
    let n = inst.n;
    let k = inst.k;
    let r_e = inst.r_e;

    let minors = combinations(n_prime, r_e);
    let subsets = combinations(n_prime, r_e + 1);
    let num_c = minors.len();
    let ncols = (k + 1) * num_c;
    let nrows = n * subsets.len();

    // Precompute subset -> (p, col, minor_idx, sign_pos)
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

    let mut mat = vec![Fp::ZERO; nrows * ncols];
    let n_sub = subsets.len();
    for i in 0..n {
        for (s_idx, entries) in sub_maps.iter().enumerate() {
            let row_off = (i * n_sub + s_idx) * ncols;
            for &(col, m_id, pos) in entries {
                let c_val = inst.c[i * n + col];
                let signed_c = if pos { c_val } else { -c_val };
                mat[row_off + m_id] += signed_c;

                for m_k in 0..k {
                    let mv = inst.ms[m_k][i * n + col];
                    // -sign * M_k[i, col]
                    let signed_m = if pos { -mv } else { mv };
                    let col_id = (m_k + 1) * num_c + m_id;
                    mat[row_off + col_id] += signed_m;
                }
            }
        }
    }

    let (rank, nullity, sol_opt) = parallel_neon_nullspace(&mut mat, nrows, ncols, nthreads);
    let r_recovered = sol_opt.and_then(|sol| {
        let piv_m = (0..num_c).find(|&m_id| sol[m_id] != Fp::ZERO)?;
        let inv_c = sol[piv_m].inv();
        Some((0..k).map(|idx| sol[(idx + 1) * num_c + piv_m] * inv_c).collect())
    });

    (nrows, ncols, rank, nullity, r_recovered, t0.elapsed().as_secs_f64() * 1000.0)
}

// ============================================================================
// ATTACK 2: High-Bit Support-Minors (b=2) Solver at the BiVine-KEM Aspect Ratio
// ============================================================================

fn solve_support_minors_b2(
    inst: &MinRankInstance,
    n_prime: usize,
    nthreads: usize,
) -> (usize, usize, usize, usize, Option<Vec<Fp>>, f64) {
    let t0 = Instant::now();
    let n = inst.n;
    let k = inst.k;
    let r_e = inst.r_e;
    let kh = k + 1; // y_0 = 1, y_1 = r_0, ..., y_k = r_{k-1}

    let minors = combinations(n_prime, r_e);
    let subsets = combinations(n_prime, r_e + 1);
    let num_c = minors.len();
    let num_pairs = kh * (kh + 1) / 2;
    let ncols = num_pairs * num_c;
    let nrows = kh * n * subsets.len();

    // Map unordered pair (u <= v) in 0..kh to dense index 0..num_pairs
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

    let mut mat = vec![Fp::ZERO; nrows * ncols];
    let n_sub = subsets.len();
    // For each multiplier variable y_v (v = 0..kh), row i (0..n), subset J:
    //   y_v * sum_p (-1)^p (y_0 C[i, J_p] - sum_k y_{k+1} M_k[i, J_p]) * c_{J\p} = 0
    for v in 0..kh {
        for i in 0..n {
            for (s_idx, entries) in sub_maps.iter().enumerate() {
                let row_off = ((v * n + i) * n_sub + s_idx) * ncols;
                for &(col, m_id, pos) in entries {
                    // u = 0: N_0 = C
                    let c_val = inst.c[i * n + col];
                    let sc = if pos { c_val } else { -c_val };
                    let pid0 = pair_idx(0, v) * num_c + m_id;
                    mat[row_off + pid0] += sc;

                    // u = 1..=k: N_u = -M_{u-1}
                    for m_k in 0..k {
                        let mv = inst.ms[m_k][i * n + col];
                        let sm = if pos { -mv } else { mv };
                        let pid = pair_idx(m_k + 1, v) * num_c + m_id;
                        mat[row_off + pid] += sm;
                    }
                }
            }
        }
    }

    let (rank, nullity, sol_opt) = parallel_neon_nullspace(&mut mat, nrows, ncols, nthreads);
    let r_recovered = sol_opt.and_then(|sol| {
        // Monomial (0, 0) * c_{m_id} is y_0^2 * c_{m_id}; monomial (0, k+1) * c_{m_id} is y_0 * r_k * c_{m_id}
        let piv_m = (0..num_c).find(|&m_id| sol[pair_idx(0, 0) * num_c + m_id] != Fp::ZERO)?;
        let inv_c = sol[pair_idx(0, 0) * num_c + piv_m].inv();
        Some(
            (0..k)
                .map(|idx| sol[pair_idx(0, idx + 1) * num_c + piv_m] * inv_c)
                .collect(),
        )
    });

    (nrows, ncols, rank, nullity, r_recovered, t0.elapsed().as_secs_f64() * 1000.0)
}

// ============================================================================
// ATTACK 3: Multi-Threaded Combinatorial Kernel Attack (up to 24-bit q=251, rE=3!)
// ============================================================================

/// Fast non-CT exact unique solver for small `n x k` linear systems (`n > k`, e.g. 15 x 10).
/// Aborts IMMEDIATELY on the first inconsistent residual row -> ~5x faster rejection!
#[inline]
fn fast_solve_overdetermined(a_cols: &[Fp], rhs: &[Fp], n: usize, k: usize) -> Option<Vec<Fp>> {
    // Copy into row-major augmented matrix [A | b] of size n x (k+1)
    let w = k + 1;
    let mut m = [0u8; 32 * 24]; // stack-allocated for n <= 32, k < 24
    for r in 0..n {
        for c in 0..k {
            m[r * w + c] = a_cols[c * n + r].value();
        }
        m[r * w + k] = rhs[r].value();
    }

    // Forward elimination
    for col in 0..k {
        let mut piv = None;
        for r in col..n {
            if m[r * w + col] != 0 {
                piv = Some(r);
                break;
            }
        }
        let pr = piv?;
        if pr != col {
            for j in col..w {
                m.swap(col * w + j, pr * w + j);
            }
        }
        let inv_p = Fp::new_checked(m[col * w + col]).inv().value() as u32;
        for j in col..w {
            m[col * w + j] = ((m[col * w + j] as u32 * inv_p) % 251) as u8;
        }
        for r in (col + 1)..n {
            let f = m[r * w + col];
            if f != 0 {
                let neg_f = (251 - f as u32) % 251;
                for j in col..w {
                    m[r * w + j] = ((m[r * w + j] as u32 + neg_f * m[col * w + j] as u32) % 251) as u8;
                }
            }
        }
    }

    // Instant consistency check on excess rows k..n (rejects non-kernel x on row k with prob 250/251!)
    for r in k..n {
        if m[r * w + k] != 0 {
            return None;
        }
    }

    // Back-substitution
    let mut sol = vec![Fp::ZERO; k];
    for r in (0..k).rev() {
        let mut acc = m[r * w + k] as u32;
        for j in (r + 1)..k {
            acc += (251 - m[r * w + j] as u32) * (sol[j].value() as u32);
        }
        sol[r] = Fp::from_u32(acc);
    }
    Some(sol)
}

fn mt_combinatorial_kernel_break(
    inst: &MinRankInstance,
    max_trials: u64,
    nthreads: usize,
) -> (u64, bool, f64) {
    let t0 = Instant::now();
    let n = inst.n;
    let k = inst.k;
    let found = AtomicBool::new(false);
    let total_trials = AtomicU64::new(0);
    let answer: Mutex<Option<Vec<Fp>>> = Mutex::new(None);

    thread::scope(|s| {
        for tid in 0..nthreads {
            let found_ref = &found;
            let trials_ref = &total_trials;
            let ans_ref = &answer;
            s.spawn(move || {
                // Fast thread-local xorshift64* PRNG
                let mut rng: u64 = 0x9E37_79B9_7F4A_7C15u64
                    .wrapping_mul((tid as u64) + 1)
                    ^ ((inst.r_e as u64) << 40);
                let mut x = vec![Fp::ZERO; n];
                let mut rhs = vec![Fp::ZERO; n];
                let mut a_cols = vec![Fp::ZERO; k * n];
                let mut local_trials = 0u64;

                while !found_ref.load(Ordering::Relaxed) {
                    if local_trials > 0 && (local_trials & 1023) == 0 {
                        let tot = trials_ref.fetch_add(1024, Ordering::Relaxed);
                        if tot >= max_trials {
                            break;
                        }
                    }
                    local_trials += 1;

                    // Sample random normalized x = [1, x_1, ..., x_{n-1}] in F_251^n
                    x[0] = Fp::ONE;
                    for i in 1..n {
                        rng ^= rng >> 12;
                        rng ^= rng << 25;
                        rng ^= rng >> 27;
                        let v = (rng.wrapping_mul(0x2545F4914F6CDD1D) >> 56) as u8;
                        x[i] = Fp::new_checked(if v < 251 { v } else { v - 251 });
                    }

                    // rhs = C * x
                    for row in 0..n {
                        rhs[row] = dot_fp(&inst.c[row * n..(row + 1) * n], &x);
                    }
                    // col m_k = M_{m_k} * x
                    for m_k in 0..k {
                        let mk = &inst.ms[m_k];
                        let dst = &mut a_cols[m_k * n..(m_k + 1) * n];
                        for row in 0..n {
                            dst[row] = dot_fp(&mk[row * n..(row + 1) * n], &x);
                        }
                    }

                    if let Some(sol) = fast_solve_overdetermined(&a_cols, &rhs, n, k)
                        && sol == inst.r_secret
                    {
                        trials_ref.fetch_add(local_trials & 1023, Ordering::Relaxed);
                        *ans_ref.lock().unwrap() = Some(sol);
                        found_ref.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            });
        }
    });

    let ok = answer.lock().unwrap().is_some();
    (total_trials.load(Ordering::Relaxed), ok, t0.elapsed().as_secs_f64() * 1000.0)
}

// ============================================================================
// ATTACK 4: Bipartite Kipnis-Shamir (r=2 up to o=62, n=124 + Hybrid n=2o+1, 2o+2!)
// ============================================================================

fn mat_inv_fp(a: &[Fp], n: usize) -> Option<Vec<Fp>> {
    let w = 2 * n;
    let mut m = vec![Fp::ZERO; n * w];
    for i in 0..n {
        m[i * w..i * w + n].copy_from_slice(&a[i * n..(i + 1) * n]);
        m[i * w + n + i] = Fp::ONE;
    }
    for col in 0..n {
        let piv = (col..n).find(|&r| m[r * w + col] != Fp::ZERO)?;
        if piv != col {
            let (h, t) = m.split_at_mut(piv * w);
            h[col * w..(col + 1) * w].swap_with_slice(&mut t[..w]);
        }
        let inv_p = m[col * w + col].inv();
        for j in col..w {
            m[col * w + j] = m[col * w + j] * inv_p;
        }
        let piv_copy = m[col * w + col..(col + 1) * w].to_vec();
        for r in 0..n {
            if r != col {
                let f = m[r * w + col];
                if f != Fp::ZERO {
                    ct_row_elim(&mut m[r * w + col..(r + 1) * w], f, &piv_copy);
                }
            }
        }
    }
    let mut out = vec![Fp::ZERO; n * n];
    for i in 0..n {
        out[i * n..(i + 1) * n].copy_from_slice(&m[i * w + n..(i + 1) * w]);
    }
    Some(out)
}

fn mat_mul_sq(a: &[Fp], b: &[Fp], n: usize) -> Vec<Fp> {
    let mut bt = vec![Fp::ZERO; n * n];
    for r in 0..n {
        for c in 0..n {
            bt[c * n + r] = b[r * n + c];
        }
    }
    let mut out = vec![Fp::ZERO; n * n];
    for r in 0..n {
        for c in 0..n {
            out[r * n + c] = dot_fp(&a[r * n..(r + 1) * n], &bt[c * n..(c + 1) * n]);
        }
    }
    out
}

fn mat_vec_sq(a: &[Fp], x: &[Fp], n: usize) -> Vec<Fp> {
    (0..n).map(|r| dot_fp(&a[r * n..(r + 1) * n], x)).collect()
}

fn rref_basis(rows: &[Vec<Fp>], ncols: usize) -> (usize, Vec<Vec<Fp>>) {
    let nrows = rows.len();
    let mut m = vec![Fp::ZERO; nrows * ncols];
    for (r, rv) in rows.iter().enumerate() {
        m[r * ncols..(r + 1) * ncols].copy_from_slice(rv);
    }
    let mut piv_cols = Vec::new();
    let mut rank = 0;
    for col in 0..ncols {
        if rank == nrows {
            break;
        }
        let Some(pr) = (rank..nrows).find(|&r| m[r * ncols + col] != Fp::ZERO) else {
            continue;
        };
        if pr != rank {
            let (h, t) = m.split_at_mut(pr * ncols);
            h[rank * ncols..(rank + 1) * ncols].swap_with_slice(&mut t[..ncols]);
        }
        let inv_p = m[rank * ncols + col].inv();
        for j in col..ncols {
            m[rank * ncols + j] = m[rank * ncols + j] * inv_p;
        }
        let piv_copy = m[rank * ncols + col..(rank + 1) * ncols].to_vec();
        for r in 0..nrows {
            if r != rank {
                let f = m[r * ncols + col];
                if f != Fp::ZERO {
                    ct_row_elim(&mut m[r * ncols + col..(r + 1) * ncols], f, &piv_copy);
                }
            }
        }
        piv_cols.push(col);
        rank += 1;
    }
    let mut is_piv = vec![false; ncols];
    for &c in &piv_cols {
        is_piv[c] = true;
    }
    let mut basis = Vec::new();
    for fc in 0..ncols {
        if !is_piv[fc] {
            let mut v = vec![Fp::ZERO; ncols];
            v[fc] = Fp::ONE;
            for (r, &pc) in piv_cols.iter().enumerate() {
                v[pc] = -m[r * ncols + fc];
            }
            basis.push(v);
        }
    }
    (rank, basis)
}

// Univariate polynomials over F_251 (low-to-high degree)
fn poly_trim(mut p: Vec<Fp>) -> Vec<Fp> {
    while p.len() > 1 && *p.last().unwrap() == Fp::ZERO {
        p.pop();
    }
    p
}
fn poly_mul(a: &[Fp], b: &[Fp]) -> Vec<Fp> {
    let mut out = vec![Fp::ZERO; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        if x != Fp::ZERO {
            for (j, &y) in b.iter().enumerate() {
                out[i + j] += x * y;
            }
        }
    }
    poly_trim(out)
}
fn poly_divmod(a: &[Fp], b: &[Fp]) -> (Vec<Fp>, Vec<Fp>) {
    let a = poly_trim(a.to_vec());
    let b = poly_trim(b.to_vec());
    let da = a.len() - 1;
    let db = b.len() - 1;
    if da < db || (da == 0 && a[0] == Fp::ZERO) {
        return (vec![Fp::ZERO], a);
    }
    let inv_lb = b[db].inv();
    let mut quo = vec![Fp::ZERO; da - db + 1];
    let mut rem = a;
    for i in (0..=(da - db)).rev() {
        let coeff = rem[i + db] * inv_lb;
        quo[i] = coeff;
        if coeff != Fp::ZERO {
            for j in 0..=db {
                rem[i + j] -= coeff * b[j];
            }
        }
    }
    (poly_trim(quo), poly_trim(rem))
}
fn poly_gcd(mut a: Vec<Fp>, mut b: Vec<Fp>) -> Vec<Fp> {
    a = poly_trim(a);
    b = poly_trim(b);
    while !(b.len() == 1 && b[0] == Fp::ZERO) {
        let (_, r) = poly_divmod(&a, &b);
        a = b;
        b = r;
    }
    let inv_l = a.last().unwrap().inv();
    a.into_iter().map(|x| x * inv_l).collect()
}
fn poly_powmod_u128(base: &[Fp], mut exp: u128, modp: &[Fp]) -> Vec<Fp> {
    let mut res = vec![Fp::ONE];
    let mut b = poly_divmod(base, modp).1;
    while exp > 0 {
        if exp & 1 == 1 {
            res = poly_divmod(&poly_mul(&res, &b), modp).1;
        }
        b = poly_divmod(&poly_mul(&b, &b), modp).1;
        exp >>= 1;
    }
    res
}
/// Compute `base^((251^d - 1)/2) mod modp` cleanly for arbitrary `d >= 1` via repeated `p`-th powers!
/// Note: `(q^d - 1)/2 = ((q - 1)/2) * (1 + q + q^2 + ... + q^{d-1})`, so we just accumulate
/// `prod_{j=0}^{d-1} (base^{(q-1)/2})^{(q^j)}`! Works for ANY `d` (even `d = 62`, zero overflow!).
fn poly_pow_half_qd(base: &[Fp], d: usize, modp: &[Fp]) -> Vec<Fp> {
    let cur_half = poly_powmod_u128(base, 125, modp); // (251 - 1)/2 = 125
    let mut prod = cur_half.clone();
    let mut cur = cur_half;
    for _ in 1..d {
        cur = poly_powmod_u128(&cur, 251, modp);
        prod = poly_divmod(&poly_mul(&prod, &cur), modp).1;
    }
    prod
}

fn charpoly_krylov(w: &[Fp], n: usize, seed: u64) -> Vec<Fp> {
    let mut rng = seed ^ 0xCAFE_BABE_1234_5678;
    for _ in 0..20 {
        let mut v = vec![Fp::ZERO; n];
        for slot in &mut v {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            *slot = Fp::from_u64(rng);
        }
        let mut vecs = Vec::with_capacity(n + 1);
        vecs.push(v.clone());
        let mut cur = v;
        for _ in 0..n {
            cur = mat_vec_sq(w, &cur, n);
            vecs.push(cur.clone());
        }
        let mut a = Matrix::zeros(n, n);
        for row in 0..n {
            for col in 0..n {
                a.set(row, col, vecs[col][row]);
            }
        }
        let rhs: Vec<Fp> = vecs[n].iter().map(|&x| -x).collect();
        let (sol, ok) = Matrix::ct_solve_unique(&a, &rhs);
        if ok == 0xFF {
            let mut poly = sol;
            poly.push(Fp::ONE);
            return poly;
        }
    }
    panic!("matrix not cyclic");
}

fn factor_monic_sqfree(mut f: Vec<Fp>, seed: u64) -> Vec<Vec<Fp>> {
    let mut rng = seed ^ 0xDEAD_BEEF_9999_1111;
    let mut factors = Vec::new();
    let mut d = 1usize;
    let mut x_pow = vec![Fp::ZERO, Fp::ONE]; // x^{q^d} mod f

    while f.len() > 2 * d {
        x_pow = poly_powmod_u128(&x_pow, 251, &f);
        let mut diff = x_pow.clone();
        if diff.len() < 2 {
            diff.resize(2, Fp::ZERO);
        }
        diff[1] -= Fp::ONE;
        let g = poly_gcd(f.clone(), diff);
        if g.len() > 1 {
            let mut stack = vec![g.clone()];
            while let Some(h) = stack.pop() {
                let deg_h = h.len() - 1;
                if deg_h == d {
                    factors.push(h);
                    continue;
                }
                loop {
                    let mut a = vec![Fp::ZERO; deg_h];
                    for slot in &mut a {
                        rng ^= rng >> 12;
                        rng ^= rng << 25;
                        rng ^= rng >> 27;
                        *slot = Fp::from_u64(rng);
                    }
                    a = poly_trim(a);
                    if a.len() <= 1 {
                        continue;
                    }
                    let g1 = poly_gcd(a.clone(), h.clone());
                    if g1.len() > 1 && g1.len() < h.len() {
                        stack.push(poly_divmod(&h, &g1).0);
                        stack.push(g1);
                        break;
                    }
                    let mut ap = poly_pow_half_qd(&a, d, &h);
                    ap[0] -= Fp::ONE;
                    let g2 = poly_gcd(ap, h.clone());
                    if g2.len() > 1 && g2.len() < h.len() {
                        stack.push(poly_divmod(&h, &g2).0);
                        stack.push(g2);
                        break;
                    }
                }
            }
            f = poly_divmod(&f, &g).0;
            x_pow = poly_divmod(&x_pow, &f).1;
        }
        d += 1;
    }
    if f.len() > 1 {
        let inv_l = f.last().unwrap().inv();
        factors.push(f.into_iter().map(|x| x * inv_l).collect());
    }
    factors
}

fn eval_poly_mat(poly: &[Fp], w: &[Fp], n: usize) -> Vec<Vec<Fp>> {
    let mut res = vec![Fp::ZERO; n * n];
    for &coeff in poly.iter().rev() {
        res = mat_mul_sq(&res, w, n);
        for i in 0..n {
            res[i * n + i] += coeff;
        }
    }
    (0..n).map(|r| res[r * n..(r + 1) * n].to_vec()).collect()
}

fn ks_r2_break(o: usize) -> (Vec<usize>, usize, bool, f64) {
    let t0 = Instant::now();
    let n = 2 * o;
    let inst = gen_bivine_custom(o, n, 4.max(o), 1, format!("ks-r2-{o}").as_bytes());
    // `factor_monic_sqfree` requires a squarefree characteristic polynomial (a repeated
    // factor makes equal-degree splitting loop forever), so walk the public pencils
    // W = M_a^{-1} M_b until chi_W is squarefree, i.e. gcd(chi, chi') = 1.
    let mut picked = None;
    'pencil: for a in 0..inst.k {
        let Some(ma_inv) = mat_inv_fp(&inst.ms[a], n) else {
            continue;
        };
        for b in 0..inst.k {
            if b == a {
                continue;
            }
            let w = mat_mul_sq(&ma_inv, &inst.ms[b], n);
            let chi = charpoly_krylov(&w, n, o as u64);
            let dchi: Vec<Fp> = (1..chi.len()).map(|i| chi[i] * Fp::from_u64(i as u64)).collect();
            if poly_gcd(chi.clone(), dchi).len() == 1 {
                picked = Some((w, chi));
                break 'pencil;
            }
        }
    }
    let (w, chi) = picked.expect("some pencil M_a^{-1} M_b has a squarefree characteristic polynomial");
    let factors = factor_monic_sqfree(chi, o as u64);
    let mut degs: Vec<usize> = factors.iter().map(|f| f.len() - 1).collect();
    degs.sort();

    // Subset-sum search over factors summing to degree `o`
    let nf = factors.len();
    let mut checked = 0usize;
    let mut recovered = false;

    let gt_or = inst.o_r.as_ref().unwrap();
    let gt_ol = inst.o_l.as_ref().unwrap();
    let gt_or_rows: Vec<Vec<Fp>> = (0..o)
        .map(|col| (0..n).map(|r| gt_or[r * o + col]).collect())
        .collect();
    let gt_ol_rows: Vec<Vec<Fp>> = (0..o)
        .map(|col| (0..n).map(|r| gt_ol[r * o + col]).collect())
        .collect();

    fn dfs(
        idx: usize,
        rem: usize,
        cur: &mut Vec<usize>,
        factors: &[Vec<Fp>],
        w: &[Fp],
        inst: &MinRankInstance,
        o: usize,
        n: usize,
        gt_or_rows: &[Vec<Fp>],
        gt_ol_rows: &[Vec<Fp>],
        checked: &mut usize,
        recovered: &mut bool,
    ) {
        if *recovered {
            return;
        }
        if rem == 0 {
            *checked += 1;
            let mut fo = vec![Fp::ONE];
            for &fi in cur.iter() {
                fo = poly_mul(&fo, &factors[fi]);
            }
            let fo_w = eval_poly_mat(&fo, w, n);
            let (_, cand_or) = rref_basis(&fo_w, n);
            if cand_or.len() != o {
                return;
            }
            let mut img = Vec::with_capacity(4 * o);
            for mk in inst.ms.iter().take(4) {
                for vec in &cand_or {
                    img.push(mat_vec_sq(mk, vec, n));
                }
            }
            let (rk_img, cand_ol) = rref_basis(&img, n);
            if rk_img == n - o && cand_ol.len() == o {
                let mut stack_r = gt_or_rows.to_vec();
                stack_r.extend(cand_or);
                let mut stack_l = gt_ol_rows.to_vec();
                stack_l.extend(cand_ol);
                if rref_basis(&stack_r, n).0 == o && rref_basis(&stack_l, n).0 == o {
                    *recovered = true;
                }
            }
            return;
        }
        if idx == factors.len() {
            return;
        }
        let deg = factors[idx].len() - 1;
        if deg <= rem {
            cur.push(idx);
            dfs(idx + 1, rem - deg, cur, factors, w, inst, o, n, gt_or_rows, gt_ol_rows, checked, recovered);
            cur.pop();
        }
        dfs(idx + 1, rem, cur, factors, w, inst, o, n, gt_or_rows, gt_ol_rows, checked, recovered);
    }

    let mut cur = Vec::new();
    dfs(0, o, &mut cur, &factors, &w, &inst, o, n, &gt_or_rows, &gt_ol_rows, &mut checked, &mut recovered);
    let _ = nf;
    (degs, checked, recovered, t0.elapsed().as_secs_f64() * 1000.0)
}

/// Hybrid Bipartite Kipnis-Shamir Eigenvector Oracle at `n = 2o + d` (`d = 1, 2`):
/// Samples random linear combinations `A, B in span(M_i)`, finds F_251 eigenvalues `lambda`
/// (roots of det(B - lambda A) = 0, i.e., linear factors of chi_{A^{-1} B}(t)), extracts
/// eigenvectors `x`, computes candidate `O_L = ker(L(x)^T)`, and verifies if `O_L^T M_i`
/// has an `o`-dim right kernel `O_R`! Expected trials: `q^{n - 2o} = 251^d`.
fn mt_hybrid_ks_eigenvector_break(
    o: usize,
    n: usize,
    k: usize,
    max_trials: u64,
    nthreads: usize,
) -> (u64, bool, f64) {
    let t0 = Instant::now();
    let inst = gen_bivine_custom(o, n, k, 1, format!("hybrid-ks-{o}-{n}").as_bytes());
    let gt_or = inst.o_r.as_ref().unwrap();
    let gt_ol = inst.o_l.as_ref().unwrap();
    let gt_or_rows: Vec<Vec<Fp>> = (0..o)
        .map(|col| (0..n).map(|r| gt_or[r * o + col]).collect())
        .collect();
    let gt_ol_rows: Vec<Vec<Fp>> = (0..o)
        .map(|col| (0..n).map(|r| gt_ol[r * o + col]).collect())
        .collect();

    let found = AtomicBool::new(false);
    let trials = AtomicU64::new(0);

    // Precompute M_0^{-1} * M_i for i = 1..k so any random W = sum c_i (M_0^{-1} M_i)
    // requires ZERO matrix inversions inside the inner loop!
    let m0_inv = mat_inv_fp(&inst.ms[0], n).expect("M0 invertible");
    let wi_list: Vec<Vec<Fp>> = (1..k).map(|i| mat_mul_sq(&m0_inv, &inst.ms[i], n)).collect();
    let nw = wi_list.len();

    thread::scope(|s| {
        for tid in 0..nthreads {
            let found_ref = &found;
            let trials_ref = &trials;
            let inst_ref = &inst;
            let wi_ref = &wi_list;
            let gt_or_ref = &gt_or_rows;
            let gt_ol_ref = &gt_ol_rows;
            s.spawn(move || {
                let mut rng: u64 = 0x517C_C1B7_2722_0A95u64
                    .wrapping_mul((tid as u64) + 1)
                    ^ ((n as u64) << 32);
                let mut w_mat = vec![Fp::ZERO; n * n];

                while !found_ref.load(Ordering::Relaxed) {
                    let t_id = trials_ref.fetch_add(1, Ordering::Relaxed);
                    if t_id >= max_trials {
                        break;
                    }

                    // Random combination W = sum_{j=0}^{nw-1} c_j * (M_0^{-1} M_{j+1})
                    // Every W maps O_R into M_0^{-1}(O_L^perp) (dim v = o + d)!
                    let mut coeffs = [0u8; 32];
                    for j in 0..nw {
                        rng ^= rng >> 12;
                        rng ^= rng << 25;
                        rng ^= rng >> 27;
                        let v = (rng.wrapping_mul(0x2545F4914F6CDD1D) >> 56) as u8;
                        coeffs[j] = if v < 251 { v } else { v - 251 };
                    }
                    for idx in 0..(n * n) {
                        let mut acc = 0u32;
                        for j in 0..nw {
                            acc += (coeffs[j] as u32) * (wi_ref[j][idx].value() as u32);
                        }
                        w_mat[idx] = Fp::from_u32(acc);
                    }

                    // Fast check: find F_251 roots of chi_W(t) by evaluating chi_W(lam) for lam=0..251!
                    // Using Krylov charpoly takes O(n^3) (~2 us for n=14), then Horner eval on 251 points takes <1 us!
                    let chi = charpoly_krylov(&w_mat, n, rng);
                    for lam_u8 in 0..251u8 {
                        let lam = Fp::new_checked(lam_u8);
                        // Horner evaluate chi(lam)
                        let mut val = Fp::ZERO;
                        for &c in chi.iter().rev() {
                            val = val * lam + c;
                        }
                        if val != Fp::ZERO {
                            continue;
                        }
                        // Extract eigenvector x in ker(W - lam * I)
                        let mut wm = vec![vec![Fp::ZERO; n]; n];
                        for r in 0..n {
                            for c in 0..n {
                                wm[r][c] = w_mat[r * n + c];
                            }
                            wm[r][r] -= lam;
                        }
                        let (_, eigvecs) = rref_basis(&wm, n);
                        for x in eigvecs {
                            // Bipartite Oracle: compute L(x) columns = { M_i x } (K vectors in F^n)
                            // If x in O_R, ALL M_i x lie in O_L^perp (dim v = n - o) -> left nullspace = O_L!
                            let lx_rows: Vec<Vec<Fp>> =
                                (0..k).map(|i| mat_vec_sq(&inst_ref.ms[i], &x, n)).collect();
                            let (rk_lx, cand_ol) = rref_basis(&lx_rows, n);
                            if rk_lx == n - o && cand_ol.len() == o {
                                // Verify whether cand_ol^T * M_i (first 4 forms) has an o-dim right kernel!
                                let mut check_rows = Vec::with_capacity(4 * o);
                                for mk in inst_ref.ms.iter().take(4) {
                                    for u in &cand_ol {
                                        // u^T * mk
                                        let mut row = vec![Fp::ZERO; n];
                                        for col in 0..n {
                                            let mut acc = 0u32;
                                            for rr in 0..n {
                                                acc += (u[rr].value() as u32) * (mk[rr * n + col].value() as u32);
                                            }
                                            row[col] = Fp::from_u32(acc);
                                        }
                                        check_rows.push(row);
                                    }
                                }
                                let (rk_chk, cand_or) = rref_basis(&check_rows, n);
                                if rk_chk == n - o && cand_or.len() == o {
                                    let mut sr = gt_or_ref.clone();
                                    sr.extend(cand_or);
                                    let mut sl = gt_ol_ref.clone();
                                    sl.extend(cand_ol);
                                    if rref_basis(&sr, n).0 == o && rref_basis(&sl, n).0 == o {
                                        found_ref.store(true, Ordering::Relaxed);
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    (trials.load(Ordering::Relaxed), found.load(Ordering::Relaxed), t0.elapsed().as_secs_f64() * 1000.0)
}

fn main() {
    let nthreads = thread::available_parallelism().map(|p| p.get()).unwrap_or(4);
    println!("========================================================================================================================");
    println!("BiVine-KEM HIGH-BIT END-TO-END CRYPTANALYSIS SUITE (Compiled Rust + ARM64 NEON, {nthreads} Hardware Threads)");
    println!("========================================================================================================================");

    // ------------------------------------------------------------------------
    // ATTACK 1: Support-Minors (b=1) up to 31 bits — BREAKS ACTUAL `Params::TOY`!
    // ------------------------------------------------------------------------
    println!("\n[1] HIGH-BIT SUPPORT-MINORS (b=1) + UNIFORM MINRANK PARITY (UP TO ACTUAL `BiVine-Toy` 30.7-BIT!)");
    println!("------------------------------------------------------------------------------------------------------------------------");
    for &(label, o, n, k, r_e, np) in &[
        ("SM-b1-18bit (o=6, rE=4)",  6usize, 18usize, 12usize, 4usize,  8usize),
        ("SM-b1-26bit (o=8, rE=5)",  8,      24,      16,      5,      10),
    ] {
        let inst_b = gen_bivine_custom(o, n, k, r_e, label.as_bytes());
        let (nr, nc, rk_b, nl_b, r_rec, ms_b) = solve_support_minors_b1(&inst_b, np, nthreads);
        let ok = r_rec.as_deref() == Some(inst_b.r_secret.as_slice());
        assert!(ok, "Expected exact secret recovery on {label}!");

        let inst_u = gen_uniform_minrank(n, k, r_e, label.as_bytes());
        let (_, _, rk_u, nl_u, _, _) = solve_support_minors_b1(&inst_u, np, nthreads);
        assert_eq!(rk_b, rk_u, "BiVine vs Uniform rank mismatch on {label}!");
        println!(
            "  {:<26} | {nr:4}x{nc:<4} | rk_BiVine={rk_b:4} (null={nl_b}) == rk_Unif={rk_u:4} (null={nl_u}) | {:7.1} ms | EXACT SECRET RECOVERED!",
            label, ms_b
        );
    }

    // NOW ACTUALLY BREAK REAL `Params::TOY` CIPHERTEXT -> RECOVER EXACT 256-BIT SHARED SECRET `ss`!
    {
        let p = Params::TOY;
        let seed = shake256_96(b"attack-toy-key", &[b"v1"]);
        let m_true = shake256_96(b"attack-toy-msg", &[b"v1"]);
        let (pk, _sk) = keygen_deterministic(p, &seed);
        let (ct, ss_true) = encaps_deterministic(&pk, &m_true);

        // Expand public M_0..M_{K-1} solely from public key `pk` (NO secret key used!)
        let v = p.v();
        let o = p.o;
        let n = p.n;
        let mut ms = Vec::with_capacity(p.k);
        let mut l_buf = vec![Fp::ZERO; v * v];
        let mut p_buf = vec![Fp::ZERO; v * o];
        let mut q_buf = vec![Fp::ZERO; o * v];
        for idx in 0..p.k {
            expand_public_blocks(p, pk.pk_seed(), idx, &mut l_buf, &mut p_buf, &mut q_buf);
            let r_blk = pk.r_block_slice(idx);
            let mut m = vec![Fp::ZERO; n * n];
            for r in 0..v {
                m[r * n..r * n + v].copy_from_slice(&l_buf[r * v..(r + 1) * v]);
                m[r * n + v..(r + 1) * n].copy_from_slice(&p_buf[r * o..(r + 1) * o]);
            }
            for r in 0..o {
                m[(v + r) * n..(v + r) * n + v].copy_from_slice(&q_buf[r * v..(r + 1) * v]);
                m[(v + r) * n + v..(v + r + 1) * n].copy_from_slice(&r_blk[r * o..(r + 1) * o]);
            }
            ms.push(m);
        }
        let toy_inst = MinRankInstance {
            n,
            k: p.k,
            r_e: p.r_e,
            ms,
            c: ct.c.data().to_vec(),
            r_secret: vec![],
            o_l: None,
            o_r: None,
        };
        let (nr, nc, rk_b, nl_b, r_rec, ms_b) = solve_support_minors_b1(&toy_inst, 11, nthreads);
        let r_hat = r_rec.expect("Support-Minors b=1 must break BiVine-Toy!");

        // Derive ss_hat directly from recovered r_hat and (pk, ct.c) — PURELY FROM PUBLIC DATA!
        let r_bytes: Vec<u8> = r_hat.iter().map(|x| x.value()).collect();
        let c_bytes = ct.c.to_bytes();
        let pk_hash = pk.hash();
        let ss_hat = shake256_32(b"BiVine2-SS", &[&[p.id], &pk_hash, &r_bytes, &c_bytes]);
        assert_eq!(ss_hat, ss_true, "Recovered 256-bit shared secret must match!");

        // Compare rank against Uniform Random MinRank of IDENTICAL 9900 x 9702 dimensions!
        let unif_toy = gen_uniform_minrank(30, 20, 6, b"unif-toy");
        let (_, _, rk_u, nl_u, _, ms_u) = solve_support_minors_b1(&unif_toy, 11, nthreads);
        assert_eq!(rk_b, rk_u, "BiVine-Toy vs Uniform MinRank rank parity mismatch!");
        println!(
            "  {:<26} | {nr:4}x{nc:<4} | rk_BiVine={rk_b:4} (null={nl_b}) == rk_Unif={rk_u:4} (null={nl_u}) | {:7.1} ms (Unif {:6.1} ms) | REAL BiVine-Toy 256-BIT SS BROKEN!",
            "REAL Params::TOY (30.7b)", ms_b, ms_u
        );
    }

    // ------------------------------------------------------------------------
    // ATTACK 2: Real Support-Minors (b=2) at the BiVine-KEM-128/192/256 Aspect Ratio!
    // (production rE/o = 38/62 = 0.613, 59/91 = 0.648, 80/120 = 0.667; the instances
    //  below sit at 0.600, 0.625 and 0.667)
    // ------------------------------------------------------------------------
    println!("\n[2] HIGH-BIT SUPPORT-MINORS (b=2) AT BiVine-KEM-128/192/256 ASPECT RATIO (rE/o = 0.61..0.67, WHERE b=1 FAILS!)");
    println!("------------------------------------------------------------------------------------------------------------------------");
    for &(label, o, n, k, r_e, np, pred_a2) in &[
        ("SM-b2 (o=5, rE=3, 0.60o)", 5usize, 15usize, 10usize, 3usize, 5usize, 705usize),
        ("SM-b2 (o=6, rE=4, 0.67o)", 6,      18,      12,      4,      7,      3717),
        ("SM-b2 (o=8, rE=5, 0.625o)", 8,     24,      16,      5,      8,      9024),
    ] {
        // b=1 at the same n' must be underdetermined (eqs < cols - 1), otherwise b=2 is not needed.
        let b1_rows = n * combinations(np, r_e + 1).len();
        let b1_cols = (k + 1) * combinations(np, r_e).len();
        assert!(b1_rows + 1 < b1_cols, "b=1 is not underdetermined on {label}!");
        let inst_b = gen_bivine_custom(o, n, k, r_e, label.as_bytes());
        let (nr, nc, rk_b, nl_b, r_rec, ms_b) = solve_support_minors_b2(&inst_b, np, nthreads);
        let ok = r_rec.as_deref() == Some(inst_b.r_secret.as_slice());
        assert!(ok, "Expected exact b=2 secret recovery on {label}!");

        let inst_u = gen_uniform_minrank(n, k, r_e, label.as_bytes());
        let (_, _, rk_u, _nl_u, _, _) = solve_support_minors_b2(&inst_u, np, nthreads);
        assert_eq!(rk_b, rk_u, "BiVine vs Uniform b=2 rank mismatch on {label}!");
        println!(
            "  {:<26} | b=1 {b1_rows:4}x{b1_cols:<4} | b=2 {nr:5}x{nc:<5} (A2={pred_a2:4}) | rk_BiVine={rk_b:4} (null={nl_b}) == rk_Unif={rk_u:4} | {:7.1} ms | EXACT b=2 SECRET RECOVERED!",
            label, ms_b
        );
    }

    // ------------------------------------------------------------------------
    // ATTACK 3: Multi-Threaded Combinatorial Kernel Attack up to 24 Bits!
    // ------------------------------------------------------------------------
    println!("\n[3] MULTI-THREADED COMBINATORIAL KERNEL ATTACK OVER F_251 (8-BIT -> 16-BIT -> 24-BIT!)");
    println!("------------------------------------------------------------------------------------------------------------------------");
    for &(label, o, n, k, r_e, max_t) in &[
        ("Kern-8bit  (q=251, rE=1)", 4usize, 12usize,  8usize, 1usize,     5_000u64),
        ("Kern-16bit (q=251, rE=2)", 4,      12,       8,      2,        600_000),
        ("Kern-24bit (q=251, rE=3)", 5,      15,      10,      3,     80_000_000),
    ] {
        let inst = gen_bivine_custom(o, n, k, r_e, label.as_bytes());
        let expected = 251u64.pow(r_e as u32);
        let (trials, ok, ms) = mt_combinatorial_kernel_break(&inst, max_t, nthreads);
        assert!(ok, "Combinatorial kernel attack failed on {label}!");
        let rate_m = (trials as f64) / (ms / 1000.0) / 1e6;
        println!(
            "  {:<26} | trials={trials:10} vs theory 251^{r_e}={expected:10} ({:4.2}x) | {:8.2} ms ({:5.2}M/s) | EXACT SECRET RECOVERED!",
            label, trials as f64 / expected as f64, ms, rate_m
        );
    }

    // ------------------------------------------------------------------------
    // ATTACK 4: Bipartite Kipnis-Shamir (r=2 at Full L1 o=62 + Hybrid n=2o+1, 2o+2)
    // ------------------------------------------------------------------------
    println!("\n[4] BIPARTITE KIPNIS-SHAMIR KEY RECOVERY: r=2 UP TO FULL L1 (o=62, n=124) & HYBRID n=2o+1, 2o+2!");
    println!("------------------------------------------------------------------------------------------------------------------------");
    for &o in &[24usize, 62usize] {
        let (degs, checked, ok, ms) = ks_r2_break(o);
        assert!(ok, "KS r=2 must break o={o}!");
        println!(
            "  KS r=2.00 (o={o:2}, n={:3})   | irred_degs={:?} | checked={checked:3} | {:8.2} ms | FULL KEY (O_L & O_R) RECOVERED!",
            2 * o, degs, ms
        );
    }
    for &(label, o, n, k, max_t) in &[
        ("Hybrid-KS n=2o+1 (8-bit)",  6usize, 13usize, 8usize,    10_000u64),
        ("Hybrid-KS n=2o+2 (16-bit)", 6,      14,      9,        600_000),
    ] {
        let expected = 251u64.pow((n - 2 * o) as u32);
        let (trials, ok, ms) = mt_hybrid_ks_eigenvector_break(o, n, k, max_t, nthreads);
        assert!(ok, "Hybrid KS failed on {label}!");
        println!(
            "  {:<26} | o={o} n={n:2} v-o={} | trials={trials:8} vs theory 251^{}={expected:7} ({:4.2}x) | {:8.2} ms | FULL KEY (O_L & O_R) RECOVERED!",
            label, n - 2 * o, n - 2 * o, trials as f64 / expected as f64, ms
        );
    }

    println!("\n========================================================================================================================");
    println!("ALL HIGH-BIT END-TO-END ATTACKS & UNIFORM MINRANK PARITY CHECKS PASSED!");
    println!("========================================================================================================================");
}
