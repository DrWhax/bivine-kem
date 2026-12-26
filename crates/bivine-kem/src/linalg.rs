//! Dense linear algebra over F_251.
//!
//! Uses batched `u64` accumulation before a single Barrett reduction per output entry
//! for high throughput, plus constant-time field arithmetic throughout.

use alloc::vec;
use alloc::vec::Vec;

use crate::field::{Fp, zeroize_bytes, zeroize_fp};
use crate::simd::{ct_cswap_slice, ct_elim_or_write, ct_row_elim, ct_select_into, dot_fp};

/// Row-major dense matrix over F_251.
///
/// Invariant: `data.len() == rows * cols`. Fields are crate-private so external callers can
/// only build a `Matrix` through checked constructors (`zeros`, `from_vec`, `from_bytes`);
/// `data_mut` hands out a fixed-length slice, so the invariant cannot be broken from outside.
/// Matrices may hold secret material (transposed key copies, kernel vectors), so the buffer
/// is wiped on drop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: Vec<Fp>,
}

impl Drop for Matrix {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl Matrix {
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Row-major entries (`rows * cols` elements).
    #[inline]
    pub fn data(&self) -> &[Fp] {
        &self.data
    }

    /// Mutable row-major entries. The slice length is fixed, preserving the shape invariant.
    #[inline]
    pub fn data_mut(&mut self) -> &mut [Fp] {
        &mut self.data
    }

    /// Panics if `rows * cols` overflows `usize` (checked in every build profile, so the
    /// `data.len() == rows * cols` invariant cannot be satisfied by wrap-around in release).
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let len = rows.checked_mul(cols).expect("Matrix dimensions overflow usize");
        Self {
            rows,
            cols,
            data: vec![Fp::ZERO; len],
        }
    }

    /// Panics if `rows * cols` overflows `usize` or differs from `data.len()`.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<Fp>) -> Self {
        let len = rows.checked_mul(cols).expect("Matrix dimensions overflow usize");
        assert_eq!(len, data.len());
        Self { rows, cols, data }
    }

    /// Returns `None` if `rows * cols` overflows `usize`, differs from `bytes.len()`, or any
    /// byte is not a canonical F_251 element.
    pub fn from_bytes(rows: usize, cols: usize, bytes: &[u8]) -> Option<Self> {
        if rows.checked_mul(cols) != Some(bytes.len()) {
            return None;
        }
        let mut data = Vec::with_capacity(bytes.len());
        for &b in bytes {
            data.push(Fp::from_canonical(b)?);
        }
        Some(Self { rows, cols, data })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.data.iter().map(|x| x.value()).collect()
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> Fp {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: Fp) {
        self.data[r * self.cols + c] = val;
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[Fp] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [Fp] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            let src = self.row(r);
            for c in 0..self.cols {
                out.data[c * self.rows + r] = src[c];
            }
        }
        out
    }

    /// Matrix multiplication `self * rhs` using ARM NEON dot products.
    /// Transposes `rhs` once so inner loop is contiguous sequential NEON FMA.
    pub fn mul(&self, rhs: &Matrix) -> Matrix {
        assert_eq!(self.cols, rhs.rows);
        let m = self.rows;
        let n = rhs.cols;
        let mut rhs_t = rhs.transpose();
        let mut out = Matrix::zeros(m, n);
        for i in 0..m {
            let a_row = self.row(i);
            let c_row = out.row_mut(i);
            for j in 0..n {
                c_row[j] = dot_fp(a_row, rhs_t.row(j));
            }
        }
        rhs_t.zeroize();
        out
    }

    /// Computes `self * rhs^T` directly without transposing `rhs` using ARM NEON dot products.
    pub fn mul_rhs_transpose(&self, rhs: &Matrix) -> Matrix {
        assert_eq!(self.cols, rhs.cols);
        let m = self.rows;
        let n = rhs.rows;
        let mut out = Matrix::zeros(m, n);
        for i in 0..m {
            let a_row = self.row(i);
            let c_row = out.row_mut(i);
            for j in 0..n {
                c_row[j] = dot_fp(a_row, rhs.row(j));
            }
        }
        out
    }

    /// Compute rank over F_251 via Gaussian elimination.
    pub fn rank(&self) -> usize {
        let mut a = self.clone();
        let mut r = 0;
        for c in 0..a.cols {
            if r == a.rows {
                break;
            }
            let mut piv = None;
            for i in r..a.rows {
                if a.get(i, c).value() != 0 {
                    piv = Some(i);
                    break;
                }
            }
            let Some(p) = piv else { continue };
            if p != r {
                a.swap_rows(r, p);
            }
            let inv = a.get(r, c).inv();
            for j in c..a.cols {
                let v = a.get(r, j) * inv;
                a.set(r, j, v);
            }
            for i in (r + 1)..a.rows {
                let factor = a.get(i, c);
                if factor.value() != 0 {
                    for j in c..a.cols {
                        let v = a.get(i, j) - factor * a.get(r, j);
                        a.set(i, j, v);
                    }
                }
            }
            r += 1;
        }
        r
    }

    /// Compute a basis of the right nullspace `{ x in F_251^cols : self * x = 0 }`.
    /// Returns a list of basis vectors (each of length `self.cols`).
    pub fn right_nullspace(&self) -> Vec<Vec<Fp>> {
        let mut a = self.clone();
        let mut piv_cols = Vec::new();
        let mut r = 0;
        for c in 0..a.cols {
            if r == a.rows {
                break;
            }
            let mut piv = None;
            for i in r..a.rows {
                if a.get(i, c).value() != 0 {
                    piv = Some(i);
                    break;
                }
            }
            let Some(p) = piv else { continue };
            if p != r {
                a.swap_rows(r, p);
            }
            let inv = a.get(r, c).inv();
            for j in c..a.cols {
                let v = a.get(r, j) * inv;
                a.set(r, j, v);
            }
            for i in 0..a.rows {
                if i != r {
                    let factor = a.get(i, c);
                    if factor.value() != 0 {
                        for j in c..a.cols {
                            let v = a.get(i, j) - factor * a.get(r, j);
                            a.set(i, j, v);
                        }
                    }
                }
            }
            piv_cols.push(c);
            r += 1;
        }

        let mut is_piv = vec![false; a.cols];
        for &pc in &piv_cols {
            is_piv[pc] = true;
        }

        let mut basis = Vec::with_capacity(a.cols - piv_cols.len());
        for fc in 0..a.cols {
            if !is_piv[fc] {
                let mut vec = vec![Fp::ZERO; a.cols];
                vec[fc] = Fp::ONE;
                for (row_idx, &pc) in piv_cols.iter().enumerate() {
                    vec[pc] = -a.get(row_idx, fc);
                }
                basis.push(vec);
            }
        }
        basis
    }

    /// Solve an overdetermined linear system `A * x = b` over F_251.
    /// Returns `Some(x)` iff `A` has full column rank AND `A * x = b` is consistent.
    pub fn solve_unique(a_in: &Matrix, b_in: &[Fp]) -> Option<Vec<Fp>> {
        let m = a_in.rows;
        let k = a_in.cols;
        assert_eq!(m, b_in.len());
        if m < k {
            return None;
        }
        let mut aug = Matrix::zeros(m, k + 1);
        for i in 0..m {
            aug.row_mut(i)[..k].copy_from_slice(a_in.row(i));
            aug.set(i, k, b_in[i]);
        }

        for (r, c) in (0..k).enumerate() {
            let mut piv = None;
            for i in r..m {
                if aug.get(i, c).value() != 0 {
                    piv = Some(i);
                    break;
                }
            }
            let p = piv?; // Not full column rank
            if p != r {
                aug.swap_rows(r, p);
            }
            let inv = aug.get(r, c).inv();
            for j in c..=k {
                let v = aug.get(r, j) * inv;
                aug.set(r, j, v);
            }
            for i in 0..m {
                if i != r {
                    let factor = aug.get(i, c);
                    if factor.value() != 0 {
                        for j in c..=k {
                            let v = aug.get(i, j) - factor * aug.get(r, j);
                            aug.set(i, j, v);
                        }
                    }
                }
            }
        }
        // Consistency check on remaining rows
        for i in k..m {
            if aug.get(i, k).value() != 0 {
                return None;
            }
        }
        let mut x = vec![Fp::ZERO; k];
        for i in 0..k {
            x[i] = aug.get(i, k);
        }
        Some(x)
    }

    /// Constant-time conditional row swap: swaps row `r1` and `r2` iff `mask == 0xFF`.
    #[inline]
    fn ct_cswap_rows(&mut self, r1: usize, r2: usize, mask: u8) {
        if r1 == r2 {
            return;
        }
        let cols = self.cols;
        let (lo, hi) = if r1 < r2 { (r1, r2) } else { (r2, r1) };
        let (left, right) = self.data.split_at_mut(hi * cols);
        let row_lo = &mut left[lo * cols..(lo + 1) * cols];
        let row_hi = &mut right[..cols];
        ct_cswap_slice(row_lo, row_hi, mask);
    }

    /// 100% branchless, constant-time right-nullspace extractor over F_251.
    ///
    /// Computes RREF of `self` (`m x n`) without any secret-dependent branches or memory
    /// accesses, and returns exactly `t` vectors (each of length `n`). If the true nullity
    /// is `< t`, remaining slots are filled with zero vectors; returns `(vecs, has_at_least_one_mask)`
    /// where `has_at_least_one_mask == 0xFF` iff nullity >= 1.
    pub fn ct_right_nullspace_fixed(&self, t: usize) -> (Vec<Vec<Fp>>, u8) {
        let m = self.rows;
        let n = self.cols;
        let mut a = self.clone();

        // Track for each column c: is_piv[c] in {0x00, 0xFF}, and piv_row_of_col[c]
        // Even cleaner for constant-time back-substitution: track pivot column per row!
        // Because we advance row `r` only when a pivot is found, we instead keep a fixed
        // pivot-mask table `is_piv_col[c]` and `row_for_col[c]` — OR simpler:
        // Perform full RREF with explicit `row_used[i]` mask (`0x00` unused, `0xFF` used)
        // so that EVERY column c scans ALL rows `0..m` in fixed order!
        // When column c finds its first unused row `p` with `a[p, c] != 0`:
        //   - record `piv_row[c] = p` (stored as an `m`-element one-hot mask `piv_onehot[c][i]`!)
        //   - normalize row `p` by `a[p, c].inv()` (branchless via one-hot mask!)
        //   - eliminate column `c` from ALL other rows `i != p`!
        // Zero secret-dependent row swaps, zero secret-dependent indexing!
        let mut row_used = vec![0u8; m];
        let mut is_piv_col = vec![0u8; n];
        // piv_onehot[c * m + i] == 0xFF iff row i is the pivot row for column c
        let mut piv_onehot = vec![0u8; n * m];

        let mut piv_row_buf = vec![Fp::ZERO; n];

        for c in 0..n {
            // Find first row i with (!row_used[i]) & (a[i, c] != 0)
            let mut found_mask: u8 = 0;
            for i in 0..m {
                let nz = a.get(i, c).ct_is_nonzero_mask();
                let avail = !row_used[i];
                let pick = (!found_mask) & avail & nz;
                piv_onehot[c * m + i] = pick;
                row_used[i] |= pick;
                found_mask |= pick;
            }
            is_piv_col[c] = found_mask;

            // Gather pivot row into piv_row_buf in constant time (NEON vbslq_u8)
            piv_row_buf.fill(Fp::ZERO);
            let mut piv_val = Fp::ZERO;
            for i in 0..m {
                let pm = piv_onehot[c * m + i];
                let row = a.row(i);
                piv_val = Fp::ct_select(row[c], piv_val, pm);
                ct_select_into(&mut piv_row_buf, row, pm);
            }

            // Normalize piv_row_buf by piv_val.inv() (0.inv() == 0)
            let inv = piv_val.inv();
            for j in 0..n {
                piv_row_buf[j] = piv_row_buf[j] * inv;
            }

            // Write normalized pivot row back & eliminate column c from all other rows (NEON Barrett!)
            for i in 0..m {
                let pm = piv_onehot[c * m + i];
                let factor = Fp::ct_select(Fp::ZERO, a.get(i, c), pm);
                let eff_factor = Fp::ct_select(factor, Fp::ZERO, found_mask);
                let row = a.row_mut(i);
                ct_elim_or_write(row, eff_factor, &piv_row_buf, pm);
            }
        }

        // Extract up to `t` free-column nullspace vectors in constant time!
        // A free column `fc` has `is_piv_col[fc] == 0x00`.
        // Its nullspace vector `v` has:
        //   v[fc] = 1,
        //   v[pc] = -a[piv_row(pc), fc] for every pivot column pc,
        //   v[other free cols] = 0.
        let mut out_vecs = vec![vec![Fp::ZERO; n]; t];
        let mut slot_filled = vec![0u8; t];
        let mut cur_vec = vec![Fp::ZERO; n];

        for fc in 0..n {
            let is_free = !is_piv_col[fc];

            // Build candidate nullspace vector for column `fc` unconditionally
            cur_vec.fill(Fp::ZERO);
            cur_vec[fc] = Fp::ct_select(Fp::ONE, Fp::ZERO, is_free);
            for pc in 0..n {
                // Gather a[piv_row(pc), fc] branchlessly
                let mut val = Fp::ZERO;
                for i in 0..m {
                    let pm = piv_onehot[pc * m + i];
                    val = Fp::ct_select(a.get(i, fc), val, pm);
                }
                let neg_val = -val;
                // Only write to pc if pc is a pivot column and fc is free
                let write_m = is_free & is_piv_col[pc];
                cur_vec[pc] = Fp::ct_select(neg_val, cur_vec[pc], write_m);
            }

            // Place cur_vec into the first unfilled output slot `0..t` if `is_free == 0xFF`
            let mut placed: u8 = 0;
            for s in 0..t {
                let take = is_free & (!placed) & (!slot_filled[s]);
                ct_select_into(&mut out_vecs[s], &cur_vec, take);
                slot_filled[s] |= take;
                placed |= take;
            }
        }

        let has_any = if t > 0 { slot_filled[0] } else { 0 };
        a.zeroize();
        zeroize_bytes(&mut row_used);
        zeroize_bytes(&mut is_piv_col);
        zeroize_bytes(&mut piv_onehot);
        zeroize_bytes(&mut slot_filled);
        zeroize_fp(&mut piv_row_buf);
        zeroize_fp(&mut cur_vec);
        (out_vecs, has_any)
    }

    /// 100% branchless, constant-time overdetermined linear solver for `A * x = b` (`m x k`, `m >= k`).
    ///
    /// Returns `(x, ok_mask)` where `ok_mask == 0xFF` iff `A` has full column rank `k` AND
    /// the system is consistent (`A * x == b`), and `0x00` otherwise.
    pub fn ct_solve_unique(a_in: &Matrix, b_in: &[Fp]) -> (Vec<Fp>, u8) {
        let m = a_in.rows;
        let k = a_in.cols;
        assert_eq!(m, b_in.len());
        assert!(m >= k);

        let mut aug = Matrix::zeros(m, k + 1);
        for i in 0..m {
            aug.row_mut(i)[..k].copy_from_slice(a_in.row(i));
            aug.set(i, k, b_in[i]);
        }

        let mut full_rank_mask: u8 = 0xFF;

        let mut piv_buf = vec![Fp::ZERO; k + 1];

        for c in 0..k {
            // Find first row i in c..m with aug[i, c] != 0 and swap it into row c branchlessly
            let mut found_mask: u8 = 0;
            for i in c..m {
                let nz = aug.get(i, c).ct_is_nonzero_mask();
                let swap_m = (!found_mask) & nz;
                aug.ct_cswap_rows(c, i, swap_m);
                found_mask |= nz;
            }
            full_rank_mask &= found_mask;

            // Normalize row c by aug[c, c].inv() (constant time)
            let inv = aug.get(c, c).inv();
            let piv_slice = aug.row_mut(c);
            for j in c..=k {
                piv_slice[j] = piv_slice[j] * inv;
            }
            piv_buf[c..=k].copy_from_slice(&piv_slice[c..=k]);

            // Eliminate column c from ALL rows i != c using NEON Barrett u16!
            for i in 0..m {
                if i != c {
                    let factor = aug.get(i, c);
                    ct_row_elim(&mut aug.row_mut(i)[c..=k], factor, &piv_buf[c..=k]);
                }
            }
        }

        // Check consistency on rows k..m in constant time
        let mut consistent_mask: u8 = 0xFF;
        for i in k..m {
            consistent_mask &= aug.get(i, k).ct_is_zero_mask();
        }

        let mut x = vec![Fp::ZERO; k];
        for i in 0..k {
            x[i] = aug.get(i, k);
        }
        aug.zeroize();
        zeroize_fp(&mut piv_buf);
        (x, full_rank_mask & consistent_mask)
    }

    /// 100% branchless, constant-time overdetermined linear solver for `A * x = b0 + b1` (`m x k`, `m >= k`)
    /// that NEVER recombines the 2-share right-hand side `(b0, b1)` and NEVER performs a consistency
    /// check on the redundant rows `k..m` (closing the Attack-41 chosen-CT `solve_ok` consistency oracle).
    ///
    /// Pivot selection and row elimination factors depend ONLY on `a_in` (which in `masked.rs` is
    /// uniform random full-rank across misses, consistent hits, and inconsistent hits). Row operations
    /// are applied linearly and separately to `b0` and `b1` with compiler barriers between shares.
    ///
    /// Returns `(x0, x1, full_rank_mask)` where `full_rank_mask == 0xFF` iff `rank(a_in) == k`, and
    /// whenever `a_in * x = b0 + b1` is consistent with `rank(a_in) == k`, `x0[i] + x1[i] == x[i]`.
    pub fn ct_solve_masked_rhs(a_in: &Matrix, b0_in: &[Fp], b1_in: &[Fp]) -> (Vec<Fp>, Vec<Fp>, u8) {
        let m = a_in.rows;
        let k = a_in.cols;
        assert_eq!(m, b0_in.len());
        assert_eq!(m, b1_in.len());
        assert!(m >= k);

        let mut a = a_in.clone();
        let mut b0 = b0_in.to_vec();
        let mut b1 = b1_in.to_vec();
        let mut full_rank_mask: u8 = 0xFF;
        let mut piv_buf = vec![Fp::ZERO; k];

        for c in 0..k {
            // Find first row i in c..m with a[i, c] != 0 and swap into row c branchlessly
            let mut found_mask: u8 = 0;
            for i in c..m {
                let nz = a.get(i, c).ct_is_nonzero_mask();
                let swap_m = (!found_mask) & nz;
                a.ct_cswap_rows(c, i, swap_m);
                if c != i {
                    let b0_c = b0[c];
                    let b0_i = b0[i];
                    b0[c] = core::hint::black_box(Fp::ct_select(b0_i, b0_c, swap_m));
                    b0[i] = core::hint::black_box(Fp::ct_select(b0_c, b0_i, swap_m));
                    let b1_c = b1[c];
                    let b1_i = b1[i];
                    b1[c] = core::hint::black_box(Fp::ct_select(b1_i, b1_c, swap_m));
                    b1[i] = core::hint::black_box(Fp::ct_select(b1_c, b1_i, swap_m));
                }
                found_mask |= nz;
            }
            full_rank_mask &= found_mask;

            // Normalize row c by a[c, c].inv() (constant time)
            let inv = a.get(c, c).inv();
            let piv_slice = a.row_mut(c);
            for j in c..k {
                piv_slice[j] = piv_slice[j] * inv;
            }
            piv_buf[c..k].copy_from_slice(&piv_slice[c..k]);
            let p_b0 = core::hint::black_box(b0[c] * inv);
            b0[c] = p_b0;
            let p_b1 = core::hint::black_box(b1[c] * inv);
            b1[c] = p_b1;

            // Eliminate column c from ALL rows i != c; apply linearly to b0 and b1 separately
            for i in 0..m {
                if i != c {
                    let factor = a.get(i, c);
                    ct_row_elim(&mut a.row_mut(i)[c..k], factor, &piv_buf[c..k]);
                    b0[i] = core::hint::black_box(b0[i] - factor * p_b0);
                    b1[i] = core::hint::black_box(b1[i] - factor * p_b1);
                }
            }
        }

        let x0 = b0[..k].to_vec();
        let x1 = b1[..k].to_vec();
        a.zeroize();
        zeroize_fp(&mut b0);
        zeroize_fp(&mut b1);
        zeroize_fp(&mut piv_buf);
        (x0, x1, full_rank_mask)
    }

    /// 100% branchless, constant-time overdetermined linear solver for `A * x = b0 + b1 + b2`
    /// (`m x k`, `m >= k`) preserving full 3-share (2nd-order) separation across `(b0, b1, b2)`
    /// without ever recombining any pair of RHS shares or performing a redundant-row consistency check.
    ///
    /// Returns `([x0, x1, x2], full_rank_mask)` where `x0 + x1 + x2 == x` whenever consistent.
    pub fn ct_solve_masked_rhs_3share(
        a_in: &Matrix,
        b0_in: &[Fp],
        b1_in: &[Fp],
        b2_in: &[Fp],
    ) -> ([Vec<Fp>; 3], u8) {
        let m = a_in.rows;
        let k = a_in.cols;
        assert_eq!(m, b0_in.len());
        assert_eq!(m, b1_in.len());
        assert_eq!(m, b2_in.len());
        assert!(m >= k);

        let mut a = a_in.clone();
        let mut b0 = b0_in.to_vec();
        let mut b1 = b1_in.to_vec();
        let mut b2 = b2_in.to_vec();
        let mut full_rank_mask: u8 = 0xFF;
        let mut piv_buf = vec![Fp::ZERO; k];

        for c in 0..k {
            let mut found_mask: u8 = 0;
            for i in c..m {
                let nz = a.get(i, c).ct_is_nonzero_mask();
                let swap_m = (!found_mask) & nz;
                a.ct_cswap_rows(c, i, swap_m);
                if c != i {
                    let b0_c = b0[c];
                    let b0_i = b0[i];
                    b0[c] = core::hint::black_box(Fp::ct_select(b0_i, b0_c, swap_m));
                    b0[i] = core::hint::black_box(Fp::ct_select(b0_c, b0_i, swap_m));
                    let b1_c = b1[c];
                    let b1_i = b1[i];
                    b1[c] = core::hint::black_box(Fp::ct_select(b1_i, b1_c, swap_m));
                    b1[i] = core::hint::black_box(Fp::ct_select(b1_c, b1_i, swap_m));
                    let b2_c = b2[c];
                    let b2_i = b2[i];
                    b2[c] = core::hint::black_box(Fp::ct_select(b2_i, b2_c, swap_m));
                    b2[i] = core::hint::black_box(Fp::ct_select(b2_c, b2_i, swap_m));
                }
                found_mask |= nz;
            }
            full_rank_mask &= found_mask;

            let inv = a.get(c, c).inv();
            let piv_slice = a.row_mut(c);
            for j in c..k {
                piv_slice[j] = piv_slice[j] * inv;
            }
            piv_buf[c..k].copy_from_slice(&piv_slice[c..k]);
            let p_b0 = core::hint::black_box(b0[c] * inv);
            b0[c] = p_b0;
            let p_b1 = core::hint::black_box(b1[c] * inv);
            b1[c] = p_b1;
            let p_b2 = core::hint::black_box(b2[c] * inv);
            b2[c] = p_b2;

            for i in 0..m {
                if i != c {
                    let factor = a.get(i, c);
                    ct_row_elim(&mut a.row_mut(i)[c..k], factor, &piv_buf[c..k]);
                    b0[i] = core::hint::black_box(b0[i] - factor * p_b0);
                    b1[i] = core::hint::black_box(b1[i] - factor * p_b1);
                    b2[i] = core::hint::black_box(b2[i] - factor * p_b2);
                }
            }
        }

        let x0 = b0[..k].to_vec();
        let x1 = b1[..k].to_vec();
        let x2 = b2[..k].to_vec();
        a.zeroize();
        zeroize_fp(&mut b0);
        zeroize_fp(&mut b1);
        zeroize_fp(&mut b2);
        zeroize_fp(&mut piv_buf);
        ([x0, x1, x2], full_rank_mask)
    }

    /// 100% branchless, constant-time check that `self` (`m x k`, `m >= k`) has full column rank `k`.
    /// Returns `0xFF` iff `rank(self) == k`, and `0x00` otherwise.
    pub fn ct_has_full_col_rank(&self) -> u8 {
        let m = self.rows;
        let k = self.cols;
        if m < k {
            return 0x00;
        }
        let mut a = self.clone();
        let mut full_rank_mask: u8 = 0xFF;

        let mut piv_buf = vec![Fp::ZERO; k];

        for c in 0..k {
            let mut found_mask: u8 = 0;
            for i in c..m {
                let nz = a.get(i, c).ct_is_nonzero_mask();
                let swap_m = (!found_mask) & nz;
                a.ct_cswap_rows(c, i, swap_m);
                found_mask |= nz;
            }
            full_rank_mask &= found_mask;

            let inv = a.get(c, c).inv();
            let piv_slice = a.row_mut(c);
            for j in c..k {
                piv_slice[j] = piv_slice[j] * inv;
            }
            piv_buf[c..k].copy_from_slice(&piv_slice[c..k]);
            for i in (c + 1)..m {
                let factor = a.get(i, c);
                ct_row_elim(&mut a.row_mut(i)[c..k], factor, &piv_buf[c..k]);
            }
        }
        a.zeroize();
        zeroize_fp(&mut piv_buf);
        full_rank_mask
    }

    /// Securely zeroize all matrix entries in memory using volatile writes.
    pub fn zeroize(&mut self) {
        for slot in &mut self.data {
            unsafe { core::ptr::write_volatile(slot, Fp::ZERO) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }

    #[inline]
    fn swap_rows(&mut self, r1: usize, r2: usize) {
        if r1 == r2 {
            return;
        }
        let cols = self.cols;
        let (lo, hi) = if r1 < r2 { (r1, r2) } else { (r2, r1) };
        let (left, right) = self.data.split_at_mut(hi * cols);
        left[lo * cols..(lo + 1) * cols].swap_with_slice(&mut right[..cols]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xof::Shake256;

    #[test]
    fn test_nullspace_and_solve() {
        let mut xof = Shake256::new();
        xof.update(b"linalg-test");
        let mut data = vec![Fp::ZERO; 12 * 8];
        xof.squeeze_fp_public(&mut data);
        let a = Matrix::from_vec(12, 8, data);
        assert_eq!(a.rank(), 8);

        let mut x_true = vec![Fp::ZERO; 8];
        xof.squeeze_fp_public(&mut x_true);
        let x_mat = Matrix::from_vec(8, 1, x_true.clone());
        let b_mat = a.mul(&x_mat);
        let x_rec = Matrix::solve_unique(&a, &b_mat.data).expect("should solve uniquely");
        assert_eq!(x_rec, x_true);

        // Right nullspace of transpose (8 x 12) has dim 4
        let at = a.transpose();
        let ns = at.right_nullspace();
        assert_eq!(ns.len(), 4);
        for v in &ns {
            let prod = at.mul(&Matrix::from_vec(12, 1, v.clone()));
            assert!(prod.data.iter().all(|x| x.value() == 0));
        }
    }
}
