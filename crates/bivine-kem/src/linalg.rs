//! Dense linear algebra over GF(2^8) (allocating; tests, keygen helpers and the masked path).
//!
//! Products go through the constant-time kernels of `simd`. The constant-time nullspace and
//! solver are thin wrappers over the no-alloc implementations in `decaps_core`.

use alloc::vec;
use alloc::vec::Vec;

use crate::field::{Fp, zeroize_fp};
use crate::simd::{axpy, ct_cswap_slice, ct_row_elim, dot_fp};

/// Row-major dense matrix over GF(2^8).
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

    /// Returns `None` if `rows * cols` overflows `usize` or differs from `bytes.len()`
    /// (every byte is a field element).
    pub fn from_bytes(rows: usize, cols: usize, bytes: &[u8]) -> Option<Self> {
        if rows.checked_mul(cols) != Some(bytes.len()) {
            return None;
        }
        Some(Self { rows, cols, data: Fp::slice_from_bytes(bytes).to_vec() })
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

    /// Matrix multiplication `self * rhs`: row `i` of the product is
    /// `sum_k self[i,k] * rhs.row(k)` (scalar-times-row updates, no transpose).
    pub fn mul(&self, rhs: &Matrix) -> Matrix {
        assert_eq!(self.cols, rhs.rows);
        let m = self.rows;
        let n = rhs.cols;
        let mut out = Matrix::zeros(m, n);
        for i in 0..m {
            let a_row = self.row(i);
            let c_row = &mut out.data[i * n..(i + 1) * n];
            for (kk, &a) in a_row.iter().enumerate() {
                axpy(c_row, a, rhs.row(kk));
            }
        }
        out
    }

    /// Computes `self * rhs^T` as dot products of rows.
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

    /// Compute rank via Gaussian elimination (variable time: public data and tests only).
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

    /// Compute a basis of the right nullspace `{ x in GF(2^8)^cols : self * x = 0 }` (variable time).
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

    /// Solve an overdetermined linear system `A * x = b` (variable time).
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

    /// Branchless constant-time right nullspace: exactly `t` vectors of length `n`
    /// (zero vectors if the nullity is below `t`) and a mask that is `0xFF` iff the nullity is
    /// at least 1. Allocating wrapper over [`crate::decaps_core::ct_right_nullspace`], which is
    /// the one implementation (decapsulation calls it directly).
    pub fn ct_right_nullspace_fixed(&self, t: usize) -> (Vec<Vec<Fp>>, u8) {
        let m = self.rows;
        let n = self.cols;
        let mut flat = vec![Fp::ZERO; t * n];
        let mut work_fp = vec![Fp::ZERO; m * n + 2 * n];
        let mut work_u8 = vec![0u8; m + n + n * m + t];
        let has_any = crate::decaps_core::ct_right_nullspace(&self.data, m, n, t, &mut flat, &mut work_fp, &mut work_u8);
        let out = (0..t).map(|s| flat[s * n..(s + 1) * n].to_vec()).collect();
        zeroize_fp(&mut flat);
        (out, has_any)
    }

    /// Branchless constant-time solver for the overdetermined system `A x = b` (`m x k`,
    /// `m >= k`): returns `(x, ok)` with `ok == 0xFF` iff `A` has full column rank and the system
    /// is consistent. Allocating wrapper over [`crate::decaps_core::ct_solve_unique`].
    pub fn ct_solve_unique(a_in: &Matrix, b_in: &[Fp]) -> (Vec<Fp>, u8) {
        let m = a_in.rows;
        let k = a_in.cols;
        assert_eq!(m, b_in.len());
        assert!(m >= k);
        let mut x = vec![Fp::ZERO; k];
        let mut work_fp = vec![Fp::ZERO; crate::decaps_core::solve_unique_scratch_fp_len(m, k)];
        let mut work_u8 = vec![0u8; crate::decaps_core::solve_scratch_u8_len(crate::decaps_core::pad32(m))];
        let ok = crate::decaps_core::ct_solve_unique(&a_in.data, b_in, m, k, &mut x, &mut work_fp, &mut work_u8);
        (x, ok)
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
                    b0[c] = crate::ct::opaque(Fp::ct_select(b0_i, b0_c, swap_m));
                    b0[i] = crate::ct::opaque(Fp::ct_select(b0_c, b0_i, swap_m));
                    let b1_c = b1[c];
                    let b1_i = b1[i];
                    b1[c] = crate::ct::opaque(Fp::ct_select(b1_i, b1_c, swap_m));
                    b1[i] = crate::ct::opaque(Fp::ct_select(b1_c, b1_i, swap_m));
                }
                found_mask |= nz;
            }
            full_rank_mask &= found_mask;

            // Normalize row c by a[c, c].inv() (constant time)
            let inv = a.get(c, c).inv();
            let piv_slice = a.row_mut(c);
            for j in c..k {
                piv_slice[j] *= inv;
            }
            piv_buf[c..k].copy_from_slice(&piv_slice[c..k]);
            let p_b0 = crate::ct::opaque(b0[c] * inv);
            b0[c] = p_b0;
            let p_b1 = crate::ct::opaque(b1[c] * inv);
            b1[c] = p_b1;

            // Eliminate column c from ALL rows i != c; apply linearly to b0 and b1 separately
            for i in 0..m {
                if i != c {
                    let factor = a.get(i, c);
                    ct_row_elim(&mut a.row_mut(i)[c..k], factor, &piv_buf[c..k]);
                    b0[i] = crate::ct::opaque(b0[i] - factor * p_b0);
                    b1[i] = crate::ct::opaque(b1[i] - factor * p_b1);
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
                    b0[c] = crate::ct::opaque(Fp::ct_select(b0_i, b0_c, swap_m));
                    b0[i] = crate::ct::opaque(Fp::ct_select(b0_c, b0_i, swap_m));
                    let b1_c = b1[c];
                    let b1_i = b1[i];
                    b1[c] = crate::ct::opaque(Fp::ct_select(b1_i, b1_c, swap_m));
                    b1[i] = crate::ct::opaque(Fp::ct_select(b1_c, b1_i, swap_m));
                    let b2_c = b2[c];
                    let b2_i = b2[i];
                    b2[c] = crate::ct::opaque(Fp::ct_select(b2_i, b2_c, swap_m));
                    b2[i] = crate::ct::opaque(Fp::ct_select(b2_c, b2_i, swap_m));
                }
                found_mask |= nz;
            }
            full_rank_mask &= found_mask;

            let inv = a.get(c, c).inv();
            let piv_slice = a.row_mut(c);
            for j in c..k {
                piv_slice[j] *= inv;
            }
            piv_buf[c..k].copy_from_slice(&piv_slice[c..k]);
            let p_b0 = crate::ct::opaque(b0[c] * inv);
            b0[c] = p_b0;
            let p_b1 = crate::ct::opaque(b1[c] * inv);
            b1[c] = p_b1;
            let p_b2 = crate::ct::opaque(b2[c] * inv);
            b2[c] = p_b2;

            for i in 0..m {
                if i != c {
                    let factor = a.get(i, c);
                    ct_row_elim(&mut a.row_mut(i)[c..k], factor, &piv_buf[c..k]);
                    b0[i] = crate::ct::opaque(b0[i] - factor * p_b0);
                    b1[i] = crate::ct::opaque(b1[i] - factor * p_b1);
                    b2[i] = crate::ct::opaque(b2[i] - factor * p_b2);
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
                piv_slice[j] *= inv;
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
        xof.squeeze_fp(&mut data);
        let a = Matrix::from_vec(12, 8, data);
        assert_eq!(a.rank(), 8);

        let mut x_true = vec![Fp::ZERO; 8];
        xof.squeeze_fp(&mut x_true);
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
