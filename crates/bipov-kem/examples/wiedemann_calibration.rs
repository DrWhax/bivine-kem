//! Multi-Threaded Sparse Wiedemann Solver & Tier-1 / Tier-2 Challenge Ladder Calibration.
//!
//! Empirically solves & calibrates Support-Minors over F_251 using real CSR sparse matrix-vector
//! products (`SpMV`) + Berlekamp–Massey (`Sparse Wiedemann`, O(nnz * M)) instead of O(M^3) dense GE:
//!   1. **Tier 1 (`BipOV-Chal-31`, 30.6 bits PQ: o=10, n=30, K=20, rE=6, n'=11):**
//!      Constructs the exact 9,900 x 9,702 sparse Support-Minors b=1 matrix (only ~1.45M
//!      nonzeros = 5.8 MB in CSR vs. 96 MB dense!), runs real multi-threaded Sparse Wiedemann
//!      from `(pk, ct)` alone, recovers the EXACT 256-bit shared secret `ss`, and verifies it
//!      against the published challenge commitment `97c98da5...` in `challenges/manifest.txt`!
//!   2. **Tier 2 (`BipOV-Chal-37`, 37.0 bits PQ: o=12, n=36, K=24, rE=8, n'=14):**
//!      Constructs the exact 72,072 x 75,075 (with 1 variable fixed -> 72,072 x 72,072 square!)
//!      sparse Support-Minors b=1 matrix (~15.6M nonzeros = 62 MB CSR vs. 5.2 GB dense!),
//!      measures exact multi-core SpMV throughput on this machine, and computes the exact
//!      hardware-calibrated field-op count and wall-clock time to solve Tier 2 vs.
//!      `analysis/security_estimator.py`.

#![allow(clippy::needless_range_loop)]

use std::thread;
use std::time::Instant;

use bipov_kem::field::Fp;
use bipov_kem::kem::{encaps_deterministic, expand_public_blocks, keygen_deterministic};
use bipov_kem::params::Params;
use bipov_kem::xof::shake256_32;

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

fn main() {
    let nthreads = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    println!("================================================================================");
    println!("BipOV-Challenge Multi-Threaded Sparse Wiedemann Solver & Tier-2 Calibration");
    println!("Detected {nthreads} CPU threads (F_251, packed 32-bit CSR SpMV)");
    println!("================================================================================\n");

    // ------------------------------------------------------------------------
    // PART 1: Full End-to-End Sparse Wiedemann Break of Tier 1 (BipOV-Chal-31)
    // ------------------------------------------------------------------------
    let chal31 = Params { name: "BipOV-Chal-31", id: 101, o: 10, n: 30, k: 20, r_e: 6 };
    let kg_seed = shake256_32(b"BipOV-CHALLENGE-v1-KEY", &[chal31.name.as_bytes(), &[chal31.id]]);
    let m_seed = shake256_32(b"BipOV-CHALLENGE-v1-MSG", &[chal31.name.as_bytes(), &[chal31.id]]);
    let (pk31, _sk31) = keygen_deterministic(chal31, &kg_seed);
    let (ct31, ss31_true) = encaps_deterministic(&pk31, &m_seed);
    let ms31 = expand_pk_full(chal31, &pk31.pk_seed, &pk31.r_blocks);

    let t_build = Instant::now();
    let (csr31, num_c31, _minors31) = build_sm_b1_csr(chal31, &ms31, &ct31.c.data, 11, 0x1337);
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    let m31 = csr31.ncols;
    let avg_nnz31 = csr31.nnz() as f64 / m31 as f64;
    println!(
        "[Tier 1: BipOV-Chal-31 (30.6 bits PQ)] CSR matrix: {m31} x {m31}, nnz = {} (avg {avg_nnz31:.1}/row, {:.2} MB RAM) built in {build_ms:.1} ms",
        csr31.nnz(),
        (csr31.nnz() * 4) as f64 / (1024.0 * 1024.0)
    );

    let t_solve = Instant::now();
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut next_u8 = || -> u8 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 32) % (Q as u64)) as u8
    };
    let u: Vec<u8> = (0..m31).map(|_| next_u8()).collect();
    let w: Vec<u8> = (0..m31).map(|_| next_u8()).collect();

    // 1. Krylov sequence s_k = u^T B^k w for k = 0..2*M-1
    let mut seq = vec![0u8; 2 * m31];
    let mut cur = w.clone();
    let mut next = vec![0u8; m31];
    let t_krylov = Instant::now();
    for k in 0..(2 * m31) {
        let mut dot = 0u64;
        for i in 0..m31 {
            dot += (u[i] as u64) * (cur[i] as u64);
        }
        seq[k] = Fp::from_u64(dot).value();
        if k + 1 < 2 * m31 {
            csr31.spmv_parallel(&cur, &mut next, nthreads);
            core::mem::swap(&mut cur, &mut next);
        }
    }
    let krylov_s = t_krylov.elapsed().as_secs_f64();

    // 2. Berlekamp–Massey
    let t_bm = Instant::now();
    let c_poly = berlekamp_massey(&seq);
    let deg = c_poly.len() - 1;
    let p_poly: Vec<u8> = (0..=deg).map(|j| c_poly[deg - j]).collect();
    let bm_s = t_bm.elapsed().as_secs_f64();
    assert_eq!(p_poly[0], 0, "Expected singular matrix (P[0] == 0)!");

    // 3. Recover kernel vector v = sum_{j=1}^deg P[j] B^{j-1} w
    let t_eval = Instant::now();
    let mut ker = vec![0u8; m31];
    cur.copy_from_slice(&w);
    for j in 1..=deg {
        let pj = p_poly[j] as u32;
        if pj != 0 {
            for i in 0..m31 {
                let acc = (ker[i] as u32) + pj * (cur[i] as u32);
                ker[i] = Fp::from_u32(acc).value();
            }
        }
        if j < deg {
            csr31.spmv_parallel(&cur, &mut next, nthreads);
            core::mem::swap(&mut cur, &mut next);
        }
    }
    let eval_s = t_eval.elapsed().as_secs_f64();
    let total_s = t_solve.elapsed().as_secs_f64();

    // Extract secret vector r_0..r_{K-1} and recover exact 256-bit shared secret ss!
    let piv_m = (0..num_c31).find(|&m_id| ker[m_id] != 0).expect("zero minor block");
    let inv_c0 = Fp::new_checked(ker[piv_m]).inv();
    let r_rec: Vec<u8> = (0..chal31.k)
        .map(|idx| (Fp::new_checked(ker[(idx + 1) * num_c31 + piv_m]) * inv_c0).value())
        .collect();
    let ss_rec = shake256_32(
        b"BipOV2-SS",
        &[&[chal31.id], &pk31.hash(), &r_rec, &ct31.to_bytes()],
    );
    let commit = shake256_32(
        b"BipOV-CHAL-SS-COMMIT",
        &[chal31.name.as_bytes(), &pk31.hash(), &ss_rec],
    );
    assert_eq!(ss_rec, ss31_true, "Tier-1 Sparse Wiedemann shared-secret mismatch!");
    assert_eq!(
        hex_encode(&commit),
        "97c98da5b2d5ddadbff2d83b76ba490b189c65dd3a8d6695ca91364ead37b37e",
        "Tier-1 commitment does not match challenges/manifest.txt!"
    );

    let emp_ops_31: f64 = (3.0 * m31 as f64) * (csr31.nnz() as f64) + (deg as f64) * (deg as f64);
    let cons_est_31: f64 = 3.0 * (chal31.r_e as f64 + 1.0) * (m31 as f64) * (m31 as f64);
    let std_est_31: f64 = cons_est_31 * (chal31.k as f64);
    let gops_per_s = emp_ops_31 / total_s / 1e9;
    println!(
        "  SOLVED BipOV-Chal-31 via Sparse Wiedemann in {total_s:.2}s (Krylov {krylov_s:.2}s, BM {bm_s:.2}s, Eval {eval_s:.2}s)!"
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
    // PART 2: Tier 2 (BipOV-Chal-37, 37.0 bits PQ) Exact Hardware Calibration
    // ------------------------------------------------------------------------
    let chal37 = Params { name: "BipOV-Chal-37", id: 102, o: 12, n: 36, k: 24, r_e: 8 };
    let kg37 = shake256_32(b"BipOV-CHALLENGE-v1-KEY", &[chal37.name.as_bytes(), &[chal37.id]]);
    let m37_seed = shake256_32(b"BipOV-CHALLENGE-v1-MSG", &[chal37.name.as_bytes(), &[chal37.id]]);
    let (pk37, _sk37) = keygen_deterministic(chal37, &kg37);
    let (ct37, _ss37) = encaps_deterministic(&pk37, &m37_seed);
    let ms37 = expand_pk_full(chal37, &pk37.pk_seed, &pk37.r_blocks);

    // At n'=14, C(14,8)=3003, C(14,9)=2002 -> 72,072 eqs; setting 1 variable r_0 = 1 (homog)
    // gives 72,072 cols (36 * 2002 = 72,072 equations!). Build with K_eff = 24 (drop M_0 via r_0=1
    // or use full 75,075 x 72,072 -> let's calibrate exact 72,072 x 72,072 square SpMV!).
    let t_b37 = Instant::now();
    // Pass ms37[1..] (23 matrices + C => K_eff = 24 columns per minor -> 72,072 x 72,072 exact!)
    let mut p37_cal = chal37;
    p37_cal.k = chal37.k - 1;
    let (csr37, _, _) = build_sm_b1_csr(p37_cal, &ms37[1..], &ct37.c.data, 14, 0x3737);
    let b37_ms = t_b37.elapsed().as_secs_f64() * 1000.0;
    let m37 = csr37.ncols;
    let avg_nnz37 = csr37.nnz() as f64 / m37 as f64;
    println!(
        "\n[Tier 2: BipOV-Chal-37 (37.0 bits PQ)] CSR matrix: {m37} x {m37}, nnz = {} (avg {avg_nnz37:.1}/row, {:.1} MB RAM) built in {b37_ms:.1} ms",
        csr37.nnz(),
        (csr37.nnz() * 4) as f64 / (1024.0 * 1024.0)
    );

    let sample_iters = 200usize;
    let mut x37: Vec<u8> = (0..m37).map(|i| (i % 251) as u8).collect();
    let mut y37 = vec![0u8; m37];
    let t_spmv = Instant::now();
    for _ in 0..sample_iters {
        csr37.spmv_parallel(&x37, &mut y37, nthreads);
        core::mem::swap(&mut x37, &mut y37);
    }
    let spmv_s = t_spmv.elapsed().as_secs_f64();
    let ms_per_spmv = (spmv_s / sample_iters as f64) * 1000.0;
    let est_full_wied_s = (3.0 * m37 as f64) * (spmv_s / sample_iters as f64);
    let emp_ops_37 = (3.0 * m37 as f64) * (csr37.nnz() as f64) + (m37 as f64) * (m37 as f64);
    let cons_est_37 = 3.0 * (chal37.r_e as f64 + 1.0) * (m37 as f64) * (m37 as f64);
    let std_est_37 = cons_est_37 * (chal37.k as f64);
    let gops_37 = (sample_iters as f64 * csr37.nnz() as f64) / spmv_s / 1e9;
    println!(
        "  Measured SpMV throughput ({sample_iters} iters, {nthreads} cores): {ms_per_spmv:.2} ms/SpMV ({gops_37:.2} Gops/s)"
    );
    println!(
        "  Calibrated full Tier-2 Sparse Wiedemann solve: ~{:.1}s (~{:.1} min) on this Apple Silicon host!",
        est_full_wied_s,
        est_full_wied_s / 60.0
    );
    println!(
        "  Calibrated ops: 2^{:.2} | Est(cons) 2^{:.2} (+{:.2}b safety margin) | Est(std) 2^{:.2} ({:+.2}b)",
        emp_ops_37.log2(),
        cons_est_37.log2(),
        (emp_ops_37 / cons_est_37).log2(),
        std_est_37.log2(),
        (emp_ops_37 / std_est_37).log2()
    );
}
