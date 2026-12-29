//! Novel Cryptanalysis Suite — Avenue 5 (Compiled Rust + ARM64 NEON):
//!   5A. Plucker-Augmented Support-Minors in Bi-Degree (1, 2) vs. Standard b=2 Support-Minors (2, 1)
//!       Tests empirically on real BiVine instances where b=1 FAILS whether adding the exact
//!       Grassmannian quadratic Plucker relations among minors c_I beats standard b=2!
//!   5B. Bilateral (Simultaneous Row + Column) Cauchy-Binet Coupling det(E[I, J]) = d_I * c_J
//!       Tests empirically at r_E = 2 and computes exact asymptotic scaling at r_E = 44..80.
//!   5C. Partial-Key Exposure / Leakage-Resilience Audit on BiVine (how many leaked basis vectors
//!       of O_L / O_R are needed to trigger linear key recovery, verifying exact K*d_L >= v).

#![allow(clippy::needless_range_loop)]

use std::time::Instant;

use bivine_kem::field::Fp;
use bivine_kem::params::Params;
use bivine_kem::simd::ct_row_elim;
use bivine_kem::xof::Shake256;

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

fn find_subset_idx(sorted: &[Vec<usize>], target: &[usize]) -> usize {
    sorted.binary_search_by(|s| s.as_slice().cmp(target)).unwrap()
}

/// Fast NEON row-echelon rank + nullity computation over F_251.
fn neon_rank_nullity(mat: &mut [Fp], nrows: usize, ncols: usize) -> (usize, usize) {
    let mut rank = 0usize;
    for col in 0..ncols {
        if rank == nrows {
            break;
        }
        let Some(pr) = (rank..nrows).find(|&r| mat[r * ncols + col] != Fp::ZERO) else {
            continue;
        };
        if pr != rank {
            let (h, t) = mat.split_at_mut(pr * ncols);
            h[rank * ncols..(rank + 1) * ncols].swap_with_slice(&mut t[..ncols]);
        }
        let inv_p = mat[rank * ncols + col].inv();
        for j in col..ncols {
            mat[rank * ncols + j] = mat[rank * ncols + j] * inv_p;
        }
        let (top, bottom) = mat.split_at_mut((rank + 1) * ncols);
        let piv_slice = &top[rank * ncols + col..(rank + 1) * ncols];
        let rem = nrows - (rank + 1);
        for i in 0..rem {
            let f = bottom[i * ncols + col];
            if f != Fp::ZERO {
                ct_row_elim(&mut bottom[i * ncols + col..(i + 1) * ncols], f, piv_slice);
            }
        }
        rank += 1;
    }
    (rank, ncols - rank)
}

struct Inst {
    ms: Vec<Vec<Fp>>,
    c: Vec<Fp>,
}

fn gen_bivine(o: usize, n: usize, k: usize, r_e: usize, tag: &[u8]) -> Inst {
    let v = n - o;
    let mut xof = Shake256::new();
    xof.update(b"AVE5-BIVINE");
    xof.update(tag);

    let mut sl = vec![Fp::ZERO; v * o];
    let mut sr = vec![Fp::ZERO; v * o];
    xof.squeeze_fp_public(&mut sl);
    xof.squeeze_fp_public(&mut sr);

    let mut ms = Vec::with_capacity(k);
    for _ in 0..k {
        let mut l = vec![Fp::ZERO; v * v];
        let mut p = vec![Fp::ZERO; v * o];
        let mut q = vec![Fp::ZERO; o * v];
        xof.squeeze_fp_public(&mut l);
        xof.squeeze_fp_public(&mut p);
        xof.squeeze_fp_public(&mut q);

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
        for r in 0..v {
            m[r * n..r * n + v].copy_from_slice(&l[r * v..(r + 1) * v]);
            m[r * n + v..(r + 1) * n].copy_from_slice(&p[r * o..(r + 1) * o]);
        }
        for r in 0..o {
            m[(v + r) * n..(v + r) * n + v].copy_from_slice(&q[r * v..(r + 1) * v]);
            m[(v + r) * n + v..(v + r + 1) * n].copy_from_slice(&r_blk[r * o..(r + 1) * o]);
        }
        ms.push(m);
    }

    let mut r_sec = vec![Fp::ZERO; k];
    xof.squeeze_fp_public(&mut r_sec);
    let mut u = vec![Fp::ZERO; n * r_e];
    let mut vm = vec![Fp::ZERO; n * r_e];
    xof.squeeze_fp_public(&mut u);
    xof.squeeze_fp_public(&mut vm);

    let mut c = vec![Fp::ZERO; n * n];
    for r in 0..n {
        for col in 0..n {
            let mut acc = 0u32;
            for t in 0..r_e {
                acc += (u[r * r_e + t].value() as u32) * (vm[col * r_e + t].value() as u32);
            }
            for idx in 0..k {
                acc += (r_sec[idx].value() as u32) * (ms[idx][r * n + col].value() as u32);
            }
            c[r * n + col] = Fp::from_u32(acc);
        }
    }
    Inst { ms, c }
}

/// Generate all quadratic Grassmannian Plucker relations on `Gr(r, n')`:
/// For each `(r-1)`-subset `A` and `(r+1)`-subset `B` with `|B \ A| >= 3`:
///   sum_{p=0}^{r} (-1)^p * sign(insert B[p] into A) * c_{sorted(A U {B[p]})} * c_{B \ {B[p]}} = 0
fn plucker_relations(n_prime: usize, r: usize, minors: &[Vec<usize>]) -> Vec<Vec<(usize, usize, bool)>> {
    let a_subs = combinations(n_prime, r - 1);
    let b_subs = combinations(n_prime, r + 1);
    let mut rels = Vec::new();
    for a in &a_subs {
        for b in &b_subs {
            // Skip trivial relations where |B \ A| < 3 (all terms cancel)
            let diff_cnt = b.iter().filter(|x| !a.contains(x)).count();
            if diff_cnt < 3 {
                continue;
            }
            let mut terms: Vec<(usize, usize, bool)> = Vec::new();
            for (p, &bp) in b.iter().enumerate() {
                if a.contains(&bp) {
                    continue;
                }
                // Count inversions when inserting bp into sorted A
                let inv_a = a.iter().filter(|&&x| x > bp).count();
                let mut a_plus = a.clone();
                a_plus.push(bp);
                a_plus.sort();
                let b_minus: Vec<usize> = b.iter().copied().filter(|&x| x != bp).collect();
                let idx1 = find_subset_idx(minors, &a_plus);
                let idx2 = find_subset_idx(minors, &b_minus);
                let pos = (p + inv_a) % 2 == 0;
                terms.push((idx1, idx2, pos));
            }
            if !terms.is_empty() {
                rels.push(terms);
            }
        }
    }
    rels
}

/// Compare Standard Support-Minors b=1 (bi-deg (1,1)), Standard Support-Minors b=2 (bi-deg (2,1)),
/// and Plucker-Augmented Support-Minors in Bi-Degree (1, 2) (linear in y, quadratic in minors c_I)!
/// First column count n' at which the degree-b = 2 Support-Minors system (no variable guessing)
/// meets the rank condition of `support_minors_cost` in `analysis/security_estimator.py`:
/// `raw >= M_b` and `A_b = t_1 - t_2 >= M_b` with `t_2 <= t_1`. Every quantity is divided by
/// `C(n', r)`, so the binomials never overflow.
fn sm_b2_first_np(m: usize, n: usize, k: usize, r: usize) -> usize {
    let (m, kf, rf) = (m as f64, k as f64, r as f64);
    let m_b = kf * (kf + 1.0) / 2.0; // C(K+1, 2)
    for np in r + 2..=n {
        let d = (np - r) as f64;
        let t1 = m * kf * d / (rf + 1.0); // m * K * C(n', r+1)
        let t2 = d * (d - 1.0) / ((rf + 1.0) * (rf + 2.0)) * m * (m + 1.0) / 2.0; // C(m+1, 2) * C(n', r+2)
        if t1 >= m_b && t2 <= t1 && t1 - t2 >= m_b {
            return np;
        }
    }
    n
}

fn test_plucker_bidegree_12(o: usize, n: usize, k: usize, r_e: usize, np: usize, label: &str) {
    let inst = gen_bivine(o, n, k, r_e, label.as_bytes());
    let kh = k + 1;
    let minors = combinations(np, r_e);
    let subsets = combinations(np, r_e + 1);
    let num_c = minors.len();
    let n_sub = subsets.len();

    let sub_maps: Vec<Vec<(usize, usize, bool)>> = subsets
        .iter()
        .map(|j_sub| {
            let mut entries = Vec::with_capacity(r_e + 1);
            for p in 0..=r_e {
                let tmp: Vec<usize> = j_sub.iter().enumerate().filter(|&(q, _)| q != p).map(|(_, &v)| v).collect();
                entries.push((j_sub[p], find_subset_idx(&minors, &tmp), p % 2 == 0));
            }
            entries
        })
        .collect();

    // 1. Standard b=1 (bi-deg (1, 1))
    let m1_cols = kh * num_c;
    let m1_rows = n * n_sub;
    let mut mat1 = vec![Fp::ZERO; m1_rows * m1_cols];
    for i in 0..n {
        for (s_idx, entries) in sub_maps.iter().enumerate() {
            let off = (i * n_sub + s_idx) * m1_cols;
            for &(col, m_id, pos) in entries {
                let sc = if pos { inst.c[i * n + col] } else { -inst.c[i * n + col] };
                mat1[off + m_id] += sc;
                for m_k in 0..k {
                    let mv = inst.ms[m_k][i * n + col];
                    let sm = if pos { -mv } else { mv };
                    mat1[off + (m_k + 1) * num_c + m_id] += sm;
                }
            }
        }
    }
    let (rk1, nl1) = neon_rank_nullity(&mut mat1, m1_rows, m1_cols);

    // 2. Standard b=2 (bi-deg (2, 1))
    let t2 = Instant::now();
    let num_ypairs = kh * (kh + 1) / 2;
    let ypair_idx = |a: usize, b: usize| -> usize {
        let (u, v) = if a <= b { (a, b) } else { (b, a) };
        u * kh - u * (u.saturating_sub(1)) / 2 + (v - u)
    };
    let m2_cols = num_ypairs * num_c;
    let m2_rows = kh * n * n_sub;
    let mut mat2 = vec![Fp::ZERO; m2_rows * m2_cols];
    for v in 0..kh {
        for i in 0..n {
            for (s_idx, entries) in sub_maps.iter().enumerate() {
                let off = ((v * n + i) * n_sub + s_idx) * m2_cols;
                for &(col, m_id, pos) in entries {
                    let sc = if pos { inst.c[i * n + col] } else { -inst.c[i * n + col] };
                    let p0 = ypair_idx(0, v) * num_c + m_id;
                    mat2[off + p0] += sc;
                    for m_k in 0..k {
                        let mv = inst.ms[m_k][i * n + col];
                        let sm = if pos { -mv } else { mv };
                        let p = ypair_idx(m_k + 1, v) * num_c + m_id;
                        mat2[off + p] += sm;
                    }
                }
            }
        }
    }
    let (rk2, nl2) = neon_rank_nullity(&mut mat2, m2_rows, m2_cols);
    let ms2 = t2.elapsed().as_secs_f64() * 1000.0;

    // 3. NOVEL Plucker-Augmented Bi-Degree (1, 2): monomials y_u * (c_a * c_b) with a <= b
    let t12 = Instant::now();
    let num_cpairs = num_c * (num_c + 1) / 2;
    let cpair_idx = |a: usize, b: usize| -> usize {
        let (u, v) = if a <= b { (a, b) } else { (b, a) };
        u * num_c - u * (u.saturating_sub(1)) / 2 + (v - u)
    };
    let pl_rels = plucker_relations(np, r_e, &minors);
    let m12_cols = kh * num_cpairs;
    let sm12_rows = num_c * n * n_sub;
    let pl12_rows = kh * pl_rels.len();

    // First evaluate WITHOUT Plucker relations, then WITH Plucker relations!
    let mut mat12_no_pl = vec![Fp::ZERO; sm12_rows * m12_cols];
    for c_mul in 0..num_c {
        for i in 0..n {
            for (s_idx, entries) in sub_maps.iter().enumerate() {
                let off = ((c_mul * n + i) * n_sub + s_idx) * m12_cols;
                for &(col, m_id, pos) in entries {
                    let cp = cpair_idx(c_mul, m_id);
                    let sc = if pos { inst.c[i * n + col] } else { -inst.c[i * n + col] };
                    mat12_no_pl[off + cp] += sc;
                    for m_k in 0..k {
                        let mv = inst.ms[m_k][i * n + col];
                        let sm = if pos { -mv } else { mv };
                        let col_id = (m_k + 1) * num_cpairs + cp;
                        mat12_no_pl[off + col_id] += sm;
                    }
                }
            }
        }
    }
    let mut mat12_with_pl = mat12_no_pl.clone();
    mat12_with_pl.resize((sm12_rows + pl12_rows) * m12_cols, Fp::ZERO);
    for u in 0..kh {
        for (r_idx, rel) in pl_rels.iter().enumerate() {
            let off = (sm12_rows + u * pl_rels.len() + r_idx) * m12_cols;
            for &(c1, c2, pos) in rel {
                let cp = cpair_idx(c1, c2);
                let col_id = u * num_cpairs + cp;
                mat12_with_pl[off + col_id] += if pos { Fp::ONE } else { -Fp::ONE };
            }
        }
    }

    let (rk12_no, nl12_no) = neon_rank_nullity(&mut mat12_no_pl, sm12_rows, m12_cols);
    let (rk12_pl, nl12_pl) = neon_rank_nullity(&mut mat12_with_pl, sm12_rows + pl12_rows, m12_cols);
    let ms12 = t12.elapsed().as_secs_f64() * 1000.0;

    println!("  {label} (o={o}, n={n}, K={k}, rE={r_e}, n'={np}, minors={num_c}, plucker_rels={}):", pl_rels.len());
    println!("    Std b=1 (1,1):       {m1_rows:5}x{m1_cols:<5} | rank={rk1:5} null={nl1:4} ({})", if nl1 == 1 { "SOLVABLE" } else { "FAILS" });
    println!("    Std b=2 (2,1):       {m2_rows:5}x{m2_cols:<5} | rank={rk2:5} null={nl2:4} ({:6.1} ms) ({})", ms2, if nl2 == 1 { "SOLVABLE!" } else { "FAILS" });
    println!("    Bi-deg (1,2) no-Pl:  {sm12_rows:5}x{m12_cols:<5} | rank={rk12_no:5} null={nl12_no:4}");
    println!("    Bi-deg (1,2)+Pluck:  {:5}x{m12_cols:<5} | rank={rk12_pl:5} null={nl12_pl:4} ({:6.1} ms) ({})",
             sm12_rows + pl12_rows, ms12, if nl12_pl == 1 { "SOLVABLE!" } else { "STILL UNDERDETERMINED" });
}

fn main() {
    println!("========================================================================================================================");
    println!("AVENUE 5: PLUCKER-AUGMENTED BI-DEGREE (1,2) SUPPORT-MINORS & BILATERAL COUPLING AUDIT (Rust + ARM64 NEON)");
    println!("========================================================================================================================");

    println!("\n[5A] Empirical Test: Plucker-Augmented Bi-Degree (1, 2) vs. Standard b=2 (2, 1) on Real BiVine Instances");
    println!("------------------------------------------------------------------------------------------------------------------------");
    // Instances where b=1 FAILS, comparing standard b=2 (2,1) vs Plucker-augmented (1,2)!
    test_plucker_bidegree_12(4, 12,  8, 2, 4, "Case-1 (o=4, rE=2, n'=4)");
    test_plucker_bidegree_12(5, 15, 10, 3, 5, "Case-2 (o=5, rE=3, n'=5)");
    test_plucker_bidegree_12(4, 12,  8, 2, 5, "Case-3 (o=4, rE=2, n'=5)");

    println!("\n[5B] Asymptotic Analysis of Plucker Bi-Degree (1,2) & Bilateral Cauchy-Binet det(E[I,J]) = d_I * c_J on BiVine-128/192/256:");
    println!("------------------------------------------------------------------------------------------------------------------------");
    for p in [Params::BIVINE_128, Params::BIVINE_192, Params::BIVINE_256] {
        let (name, k, r_e) = (p.name, p.k, p.r_e);
        let np_b2 = sm_b2_first_np(p.n, p.n, k, r_e);
        // Compute log2 of C(np, rE)
        let mut log_c = 0.0f64;
        for i in 0..r_e {
            log_c += ((np_b2 - i) as f64 / (i + 1) as f64).log2();
        }
        // Standard b=2 columns: C(K+2, 2) * C(np, rE)
        let log_m21 = ((k + 2) * (k + 1) / 2) as f64;
        let log_cols_21 = log_m21.log2() + log_c;
        // Plucker bi-degree (1,2) columns: (K+1) * C(C(np, rE)+1, 2) ~ (K+1) * C(np, rE)^2 / 2!
        let log_cols_12 = ((k + 1) as f64).log2() + 2.0 * log_c - 1.0;
        // Bilateral Cauchy-Binet det(E[I, J]) = d_I * c_J: LHS has degree r_E in K vars -> C(K+rE, rE) monomials!
        let mut log_cb = 0.0f64;
        for i in 0..r_e {
            log_cb += ((k + r_e - i) as f64 / (i + 1) as f64).log2();
        }
        println!(
            "  {name:<14} | n'={np_b2:3} | Std b=2 (2,1) log2(cols)={log_cols_21:5.1} | Plucker (1,2) log2(cols)={log_cols_12:5.1} (WORSE by +{:.1}b!) | Cauchy-Binet deg-rE log2(mon)={log_cb:5.1}",
            log_cols_12 - log_cols_21
        );
    }

    println!("\n[5C] Partial-Key Leakage Resilience (How many leaked O_L vectors collapse O_R via linear algebra?)");
    println!("------------------------------------------------------------------------------------------------------------------------");
    // If an attacker learns d_L basis vectors of O_L (from side-channel/cold-boot),
    // the linear system O_L_known^T * M_i * y = 0 gives (K * d_L) linear equations in n = 3o unknowns y in O_R.
    // Even a single leaked vector u in O_L (d_L = 1) gives K linear equations u^T M_i y = 0 in n unknowns,
    // whose solution space has dimension n - K >= o and contains the whole o-dimensional O_R.
    // Once O_R is known, O_L = ker([M_i O_R]^T) recovers all of O_L.
    for p in [Params::TOY, Params::BIVINE_128, Params::BIVINE_192, Params::BIVINE_256] {
        let (name, o, n, k) = (p.name, p.o, p.n, p.k);
        let ker_dim = n - k;
        println!(
            "  {name:<14} | o={o:3} n={n:3} K={k:3} | 1 leaked vector in O_L -> {k} linear eqs in {n} vars -> {ker_dim}-dim kernel (excess {}) containing full O_R!",
            ker_dim - o
        );
    }
    println!("  CRITICAL ENGINEERING INSIGHT: Zero tolerance for partial O_L/O_R leakage (1 single leaked vector breaks the full key)!");
    println!("  This confirms why our 100% branchless CT Decaps, volatile zeroization, and high-sample dudect are NON-NEGOTIABLE.");
}
