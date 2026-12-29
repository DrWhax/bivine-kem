//! The one decapsulation algorithm (SPEC.md, Section 6.4), shared by `kem::decaps`,
//! `kem::decaps_expanded` and `baremetal::decaps_baremetal`.
//!
//! Nothing here allocates: every buffer comes from caller scratch, so the same code runs on
//! bare metal. Callers differ only in how they supply the public matrices `M_0..M_{K-1}`
//! ([`PublicPasses`]): streamed from `pk_seed` one at a time ([`StreamPasses`]), or, in
//! `kem`, streamed with 4-way SHAKE128 across threads or read from a pre-expanded key.
//!
//! The FO decision is computed redundantly (two independent re-encryption checks with loop
//! counters, an independently derived reject selector, two output multiplexers that must
//! agree), and any inconsistency replaces the output with the implicit-rejection key
//! ([`CoreOutput::fault`] reports it). The masked decapsulation in `masked.rs` is a separate
//! pipeline, because every secret value there lives in shares.

use crate::ct::opaque;
use crate::domain;
use crate::field::{Fp, zeroize_bytes, zeroize_fp, zeroize_u32};
use crate::params::{Params, REJ_SEED_BYTES};
use crate::simd::{axpy_u32, ct_cswap_slice, ct_elim_or_write, ct_row_elim, ct_select_into, dot_fp};

// ---------------------------------------------------------------------------------------------
// Constant-time linear algebra (the only implementation; `linalg::Matrix` wraps these)
// ---------------------------------------------------------------------------------------------

/// Branchless constant-time right nullspace of the `m x n` matrix `mat` (row-major) over F_251.
///
/// Writes exactly `t` vectors of length `n` to `out_vecs` (`t * n`): the first `t` basis
/// vectors of the RREF nullspace, or zero vectors if the nullity is below `t`. Returns `0xFF`
/// iff the nullity is at least 1. Every row is scanned for every column in a fixed order; the
/// pivot row is tracked as a one-hot mask, so no index or branch depends on the data.
///
/// Scratch: `work_fp >= m*n + 2*n`, `work_u8 >= m + n + n*m + t`.
pub fn ct_right_nullspace(
    mat: &[Fp],
    m: usize,
    n: usize,
    t: usize,
    out_vecs: &mut [Fp],
    work_fp: &mut [Fp],
    work_u8: &mut [u8],
) -> u8 {
    let (a, rest_fp) = work_fp.split_at_mut(m * n);
    let (piv_row_buf, rest_fp) = rest_fp.split_at_mut(n);
    let (cur_vec, _) = rest_fp.split_at_mut(n);

    let (row_used, rest_u8) = work_u8.split_at_mut(m);
    let (is_piv_col, rest_u8) = rest_u8.split_at_mut(n);
    let (piv_onehot, rest_u8) = rest_u8.split_at_mut(n * m);
    let (slot_filled, _) = rest_u8.split_at_mut(t);

    a.copy_from_slice(&mat[..m * n]);
    row_used.fill(0);
    is_piv_col.fill(0);
    piv_onehot.fill(0);
    slot_filled.fill(0);
    out_vecs[..t * n].fill(Fp::ZERO);

    for c in 0..n {
        // First unused row with a nonzero entry in column c becomes the pivot row.
        let mut found_mask: u8 = 0;
        for i in 0..m {
            let nz = a[i * n + c].ct_is_nonzero_mask();
            let avail = !row_used[i];
            let pick = (!found_mask) & avail & nz;
            piv_onehot[c * m + i] = pick;
            row_used[i] |= pick;
            found_mask |= pick;
        }
        is_piv_col[c] = found_mask;

        piv_row_buf.fill(Fp::ZERO);
        let mut piv_val = Fp::ZERO;
        for i in 0..m {
            let pm = piv_onehot[c * m + i];
            let row = &a[i * n..(i + 1) * n];
            piv_val = Fp::ct_select(row[c], piv_val, pm);
            ct_select_into(piv_row_buf, row, pm);
        }

        let inv = piv_val.inv(); // 0.inv() == 0
        for j in 0..n {
            piv_row_buf[j] = piv_row_buf[j] * inv;
        }

        // Write the normalized pivot row back and eliminate column c from every other row.
        for i in 0..m {
            let pm = piv_onehot[c * m + i];
            let factor = Fp::ct_select(Fp::ZERO, a[i * n + c], pm);
            let eff_factor = Fp::ct_select(factor, Fp::ZERO, found_mask);
            let row = &mut a[i * n..(i + 1) * n];
            ct_elim_or_write(row, eff_factor, piv_row_buf, pm);
        }
    }

    // Free column fc gives the vector v[fc] = 1, v[pc] = -a[piv_row(pc), fc] for pivot columns.
    for fc in 0..n {
        let is_free = !is_piv_col[fc];
        cur_vec.fill(Fp::ZERO);
        cur_vec[fc] = Fp::ct_select(Fp::ONE, Fp::ZERO, is_free);
        for pc in 0..n {
            let mut val = Fp::ZERO;
            for i in 0..m {
                let pm = piv_onehot[pc * m + i];
                val = Fp::ct_select(a[i * n + fc], val, pm);
            }
            let write_m = is_free & is_piv_col[pc];
            cur_vec[pc] = Fp::ct_select(-val, cur_vec[pc], write_m);
        }

        let mut placed: u8 = 0;
        for s in 0..t {
            let take = is_free & (!placed) & (!slot_filled[s]);
            ct_select_into(&mut out_vecs[s * n..(s + 1) * n], cur_vec, take);
            slot_filled[s] |= take;
            placed |= take;
        }
    }

    let has_any = if t > 0 { slot_filled[0] } else { 0 };
    zeroize_fp(a);
    zeroize_fp(piv_row_buf);
    zeroize_fp(cur_vec);
    zeroize_bytes(row_used);
    zeroize_bytes(is_piv_col);
    zeroize_bytes(piv_onehot);
    zeroize_bytes(slot_filled);
    has_any
}

/// Branchless constant-time solver for the overdetermined system `A x = b`
/// (`A` is `m x k` row-major, `m >= k`). Writes `x` (`k`) and returns `0xFF` iff `A` has full
/// column rank and the system is consistent.
///
/// Scratch: `work_fp >= (m + 1) * (k + 1)`.
pub fn ct_solve_unique(
    a_in: &[Fp],
    b_in: &[Fp],
    m: usize,
    k: usize,
    x_out: &mut [Fp],
    work_fp: &mut [Fp],
) -> u8 {
    debug_assert!(m >= k);
    let cols = k + 1;
    let (aug, rest_fp) = work_fp.split_at_mut(m * cols);
    let (piv_buf, _) = rest_fp.split_at_mut(cols);

    for i in 0..m {
        aug[i * cols..i * cols + k].copy_from_slice(&a_in[i * k..(i + 1) * k]);
        aug[i * cols + k] = b_in[i];
    }

    let mut full_rank_mask: u8 = 0xFF;
    for c in 0..k {
        // Swap the first row i >= c with a nonzero entry in column c into row c.
        let mut found_mask: u8 = 0;
        for i in c..m {
            let nz = aug[i * cols + c].ct_is_nonzero_mask();
            let swap_m = (!found_mask) & nz;
            if c != i {
                let (left, right) = aug.split_at_mut(i * cols);
                ct_cswap_slice(&mut left[c * cols..(c + 1) * cols], &mut right[..cols], swap_m);
            }
            found_mask |= nz;
        }
        full_rank_mask &= found_mask;

        let inv = aug[c * cols + c].inv();
        let piv_slice = &mut aug[c * cols..(c + 1) * cols];
        for j in c..=k {
            piv_slice[j] = piv_slice[j] * inv;
        }
        piv_buf[c..=k].copy_from_slice(&piv_slice[c..=k]);

        for i in 0..m {
            if i != c {
                let factor = aug[i * cols + c];
                ct_row_elim(&mut aug[i * cols + c..i * cols + cols], factor, &piv_buf[c..=k]);
            }
        }
    }

    let mut consistent_mask: u8 = 0xFF;
    for i in k..m {
        consistent_mask &= aug[i * cols + k].ct_is_zero_mask();
    }
    for i in 0..k {
        x_out[i] = aug[i * cols + k];
    }
    zeroize_fp(aug);
    zeroize_fp(piv_buf);
    full_rank_mask & consistent_mask
}

// ---------------------------------------------------------------------------------------------
// Public matrices
// ---------------------------------------------------------------------------------------------

/// How decapsulation reads the public matrices `M_i = [[L_i, P_i], [Q_i, R_i]]`.
pub trait PublicPasses {
    /// Pass 1. For every `i` in `0..K`, column `i` of `a_right` (row-major `t*n x K`) is
    /// `[M_i x_0; ...; M_i x_{t-1}]`, and column `i` of `a_left` is
    /// `[y_0^T M_i; ...; y_{t-1}^T M_i]`. `xs`, `ys` hold `t` vectors of length `n`.
    fn pass1(&self, xs: &[Fp], ys: &[Fp], a_right: &mut [Fp], a_left: &mut [Fp], work_fp: &mut [Fp], work_u32: &mut [u32]);

    /// Pass 2. Overwrite `acc1` with `sum_i r1[i] M_i` and `acc2` with `sum_i r2[i] M_i`
    /// (`n*n` unreduced `u32` each; at most `K * 250^2 < 2^32` per entry).
    fn pass2(&self, r1: &[Fp], r2: &[Fp], acc1: &mut [u32], acc2: &mut [u32], work_fp: &mut [Fp]);
}

/// `Fp` scratch the streaming passes need: one set of blocks `L, P, Q, R`.
#[inline]
pub const fn block_scratch_len(params: Params) -> usize {
    let v = params.v();
    let o = params.o;
    v * v + 2 * v * o + o * o
}

/// Pass-1 columns of one public matrix given as blocks: writes `col_r` and `col_l` (`t*n` each).
#[allow(clippy::too_many_arguments)]
pub fn columns_from_blocks(
    params: Params,
    l: &[Fp],
    p: &[Fp],
    q: &[Fp],
    r: &[Fp],
    xs: &[Fp],
    ys: &[Fp],
    col_r: &mut [Fp],
    col_l: &mut [Fp],
    acc_n: &mut [u32],
) {
    let n = params.n;
    let v = params.v();
    let o = params.o;
    let t = params.kernel_vecs_for_solve();
    for j in 0..t {
        let x = &xs[j * n..(j + 1) * n];
        let (x_top, x_bot) = x.split_at(v);
        for row in 0..v {
            col_r[j * n + row] =
                dot_fp(&l[row * v..(row + 1) * v], x_top) + dot_fp(&p[row * o..(row + 1) * o], x_bot);
        }
        for row in 0..o {
            col_r[j * n + v + row] =
                dot_fp(&q[row * v..(row + 1) * v], x_top) + dot_fp(&r[row * o..(row + 1) * o], x_bot);
        }
    }
    for j in 0..t {
        let yv = &ys[j * n..(j + 1) * n];
        acc_n[..n].fill(0);
        for row in 0..v {
            let coeff = yv[row].value();
            axpy_u32(&mut acc_n[..v], coeff, &l[row * v..(row + 1) * v]);
            axpy_u32(&mut acc_n[v..n], coeff, &p[row * o..(row + 1) * o]);
        }
        for row in 0..o {
            let coeff = yv[v + row].value();
            axpy_u32(&mut acc_n[..v], coeff, &q[row * v..(row + 1) * v]);
            axpy_u32(&mut acc_n[v..n], coeff, &r[row * o..(row + 1) * o]);
        }
        for col in 0..n {
            col_l[j * n + col] = Fp::from_u32(acc_n[col]);
        }
    }
}

/// Pass-1 columns of one full `n x n` public matrix `mi`.
pub fn columns_from_full(params: Params, mi: &[Fp], xs: &[Fp], ys: &[Fp], col_r: &mut [Fp], col_l: &mut [Fp], acc_n: &mut [u32]) {
    let n = params.n;
    let t = params.kernel_vecs_for_solve();
    for j in 0..t {
        let x = &xs[j * n..(j + 1) * n];
        for row in 0..n {
            col_r[j * n + row] = dot_fp(&mi[row * n..(row + 1) * n], x);
        }
    }
    for j in 0..t {
        let yv = &ys[j * n..(j + 1) * n];
        acc_n[..n].fill(0);
        for row in 0..n {
            axpy_u32(&mut acc_n[..n], yv[row].value(), &mi[row * n..(row + 1) * n]);
        }
        for col in 0..n {
            col_l[j * n + col] = Fp::from_u32(acc_n[col]);
        }
    }
}

/// Pass-2 accumulation of one public matrix given as blocks: `acc1 += c1 * M_i`, `acc2 += c2 * M_i`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_blocks(params: Params, l: &[Fp], p: &[Fp], q: &[Fp], r: &[Fp], c1: u8, c2: u8, acc1: &mut [u32], acc2: &mut [u32]) {
    let n = params.n;
    let v = params.v();
    let o = params.o;
    for row in 0..v {
        let l_row = &l[row * v..(row + 1) * v];
        let p_row = &p[row * o..(row + 1) * o];
        let d1 = &mut acc1[row * n..(row + 1) * n];
        axpy_u32(&mut d1[..v], c1, l_row);
        axpy_u32(&mut d1[v..], c1, p_row);
        let d2 = &mut acc2[row * n..(row + 1) * n];
        axpy_u32(&mut d2[..v], c2, l_row);
        axpy_u32(&mut d2[v..], c2, p_row);
    }
    for row in 0..o {
        let q_row = &q[row * v..(row + 1) * v];
        let r_row = &r[row * o..(row + 1) * o];
        let d1 = &mut acc1[(v + row) * n..(v + row + 1) * n];
        axpy_u32(&mut d1[..v], c1, q_row);
        axpy_u32(&mut d1[v..], c1, r_row);
        let d2 = &mut acc2[(v + row) * n..(v + row + 1) * n];
        axpy_u32(&mut d2[..v], c2, q_row);
        axpy_u32(&mut d2[v..], c2, r_row);
    }
}

/// Expand `L_i, P_i, Q_i` from `pk_seed` with SHAKE128 (one lane).
pub fn expand_blocks(params: Params, pk_seed: &[u8; 32], idx: usize, l: &mut [Fp], p: &mut [Fp], q: &mut [Fp]) {
    let mut xof = domain::shake128(domain::PUB, params.id);
    xof.update(pk_seed);
    xof.update(&(idx as u32).to_le_bytes());
    xof.squeeze_fp_public(l);
    xof.squeeze_fp_public(p);
    xof.squeeze_fp_public(q);
}

/// `R_0..R_{K-1}` of a public key, as validated canonical bytes or as field elements.
#[derive(Clone, Copy)]
pub enum RBlocks<'a> {
    /// `K * o * o` canonical bytes (the tail of `pk_bytes`).
    Bytes(&'a [u8]),
    /// `K * o * o` field elements.
    Elems(&'a [Fp]),
}

impl RBlocks<'_> {
    #[inline]
    fn copy_block(&self, idx: usize, oo: usize, out: &mut [Fp]) {
        match self {
            RBlocks::Bytes(b) => {
                for (d, &s) in out[..oo].iter_mut().zip(&b[idx * oo..(idx + 1) * oo]) {
                    *d = Fp::new_checked(s);
                }
            }
            RBlocks::Elems(e) => out[..oo].copy_from_slice(&e[idx * oo..(idx + 1) * oo]),
        }
    }
}

/// Single-lane, single-thread streaming passes (no allocation).
pub struct StreamPasses<'a> {
    pub params: Params,
    pub pk_seed: &'a [u8; 32],
    pub r_blocks: RBlocks<'a>,
}

impl PublicPasses for StreamPasses<'_> {
    fn pass1(&self, xs: &[Fp], ys: &[Fp], a_right: &mut [Fp], a_left: &mut [Fp], work_fp: &mut [Fp], work_u32: &mut [u32]) {
        let params = self.params;
        let (n, v, o, k) = (params.n, params.v(), params.o, params.k);
        let tn = params.kernel_vecs_for_solve() * n;
        let (l, rest) = work_fp.split_at_mut(v * v);
        let (p, rest) = rest.split_at_mut(v * o);
        let (q, rest) = rest.split_at_mut(o * v);
        let (r, rest) = rest.split_at_mut(o * o);
        let (col_r, rest) = rest.split_at_mut(tn);
        let (col_l, _) = rest.split_at_mut(tn);
        for idx in 0..k {
            expand_blocks(params, self.pk_seed, idx, l, p, q);
            self.r_blocks.copy_block(idx, o * o, r);
            columns_from_blocks(params, l, p, q, r, xs, ys, col_r, col_l, work_u32);
            for row in 0..tn {
                a_right[row * k + idx] = col_r[row];
                a_left[row * k + idx] = col_l[row];
            }
        }
        zeroize_fp(col_r);
        zeroize_fp(col_l);
    }

    fn pass2(&self, r1: &[Fp], r2: &[Fp], acc1: &mut [u32], acc2: &mut [u32], work_fp: &mut [Fp]) {
        let params = self.params;
        let (v, o) = (params.v(), params.o);
        let (l, rest) = work_fp.split_at_mut(v * v);
        let (p, rest) = rest.split_at_mut(v * o);
        let (q, rest) = rest.split_at_mut(o * v);
        let (r, _) = rest.split_at_mut(o * o);
        acc1.fill(0);
        acc2.fill(0);
        for idx in 0..params.k {
            expand_blocks(params, self.pk_seed, idx, l, p, q);
            self.r_blocks.copy_block(idx, o * o, r);
            accumulate_blocks(params, l, p, q, r, r1[idx].value(), r2[idx].value(), acc1, acc2);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The core
// ---------------------------------------------------------------------------------------------

/// Secret inputs of decapsulation.
pub struct SkView<'a> {
    pub params: Params,
    /// `S_L`, `v x o` row-major.
    pub s_l: &'a [Fp],
    /// `S_R`, `v x o` row-major.
    pub s_r: &'a [Fp],
    pub s_rej: &'a [u8; REJ_SEED_BYTES],
    pub pk_hash: &'a [u8; 32],
}

/// Test-only fault hooks (all off in production builds of the public APIs).
#[derive(Copy, Clone, Default)]
pub struct CoreFaults {
    /// Abort FO check A of branch 1 before its first row.
    pub fo_a_loop_abort: bool,
    /// Flip branch 1's check-B result after it is computed.
    pub fo_b_post_flip: bool,
    /// Flip the accept selector after it is computed.
    pub any_flip: bool,
    /// Flip branch 1's reject-path precondition copy after it is computed.
    pub pre_b_flip: bool,
    /// Flip the final accept-mux selector copy (after the fault masks are computed).
    pub sel_flip: bool,
}

/// Result of [`decaps_core`].
pub struct CoreOutput {
    /// Shared secret, or the implicit-rejection key if `fault` is set.
    pub ss: [u8; 32],
    /// The redundant FO decision was inconsistent (or `tok_bad` was set).
    pub fault: bool,
}

/// `Fp` scratch needed by [`decaps_core`] (any [`PublicPasses`] implementation).
pub const fn core_scratch_fp_len(params: Params) -> usize {
    let n = params.n;
    let v = params.v();
    let o = params.o;
    let k = params.k;
    let t = params.kernel_vecs_for_solve();
    let tn = t * n;
    let base = n * n + 2 * v * o + o * n + 2 * o * o + 2 * t * o + 4 * tn + 2 * tn * k + 2 * k;
    let w_null = o * o + 2 * o;
    let w_pass = block_scratch_len(params) + 2 * tn;
    let w_solve = (tn + 1) * (k + 1);
    let w_fo = 2 * n * params.r_e;
    let a = if w_null > w_pass { w_null } else { w_pass };
    let b = if w_solve > w_fo { w_solve } else { w_fo };
    base + if a > b { a } else { b }
}

/// `u32` scratch needed by [`decaps_core`]: `2 * n * n`.
pub const fn core_scratch_u32_len(params: Params) -> usize {
    2 * params.n * params.n
}

/// `u8` scratch needed by [`decaps_core`]: `o*o + 2*o + t`.
pub const fn core_scratch_u8_len(params: Params) -> usize {
    let o = params.o;
    o * o + 2 * o + params.kernel_vecs_for_solve()
}

#[inline]
fn ct_u8_is_zero_mask(x: u8) -> u8 {
    let v = x as u16;
    (v.wrapping_sub(1) >> 8) as u8
}

#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut d = 0u8;
    for i in 0..32 {
        d |= a[i] ^ b[i];
    }
    opaque(d) == 0
}

/// The redundant FO accept/reject decision of [`decaps_core`], before the output mux.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FoDecision {
    /// `pre1a & fo_ok1`: selects which branch's `r_hat` is hashed into `ss_ok`.
    pub ok1: u8,
    /// Accept selector (after the `any_flip` hook).
    pub any_ok: u8,
    /// Independent reject selector, computed from the check-B results.
    pub nany: u8,
    /// First fault mask.
    pub fault_mask: u8,
    /// Second, independently evaluated fault mask.
    pub fault_mask2: u8,
}

/// Step 7 of [`decaps_core`]: the redundant FO accept/reject decision.
///
/// `pre1a`/`pre2a` are the accept-path precondition copies (`has_ker & solve_ok`) and
/// `pre1b`/`pre2b` the independently recomputed reject-path copies; `fo_ok1`/`fo_ok2` are the
/// check-A results and `fo_ok1b`/`fo_ok2b` the check-B results; `c1a..c2b` are the four
/// check-loop counters and `n` their expected value. Applies the `fo_b_post_flip`,
/// `pre_b_flip` and `any_flip` hooks of `faults`. All masks are `0x00`/`0xFF` in an honest run.
///
/// Lean model `foDecide` in `crates/bivine-inlean/src/gauss_jordan_refinement.rs`
/// (correctness, single-fault safety and `tok_bad` rejection are proved there).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn fo_decide(
    pre1a: u8,
    pre2a: u8,
    pre1b: u8,
    pre2b: u8,
    fo_ok1: u8,
    fo_ok1b: u8,
    fo_ok2: u8,
    fo_ok2b: u8,
    c1a: usize,
    c1b: usize,
    c2a: usize,
    c2b: usize,
    n: usize,
    tok_bad: u8,
    faults: CoreFaults,
) -> FoDecision {
    let mut fo_ok1b = fo_ok1b;
    if faults.fo_b_post_flip {
        fo_ok1b ^= 0xFF;
    }
    let mut pre1b = pre1b;
    if faults.pre_b_flip {
        pre1b ^= 0xFF;
    }
    let ok1 = pre1a & fo_ok1;
    let ok2 = pre2a & fo_ok2;
    let mut any_ok = opaque(ok1 | ok2);
    if faults.any_flip {
        any_ok ^= 0xFF;
    }
    // Independent reject selector from check B (not the complement of `any_ok`).
    let nok1 = !(pre1b & fo_ok1b);
    let nok2 = !(pre2b & fo_ok2b);
    let nany = opaque(nok1 & nok2);
    // Fault syndrome: the selectors must be complementary, every duplicated selector input
    // must agree with its twin (compared directly, so whether a fault aborts never depends on
    // the kernel/solve bits or on whether re-encryption succeeded), and every check loop must
    // have run to completion.
    let n_exp = opaque(n);
    let cnt_bad = ((c1a != n_exp) | (c1b != n_exp) | (c2a != n_exp) | (c2b != n_exp)) as u8;
    let dup_diff = (fo_ok1 ^ fo_ok1b) | (fo_ok2 ^ fo_ok2b) | (pre1a ^ pre1b) | (pre2a ^ pre2b);
    let fault = !(any_ok ^ nany) | dup_diff | 0u8.wrapping_sub(cnt_bad) | tok_bad;
    let fault_mask = opaque(!ct_u8_is_zero_mask(fault));
    // Second, independently evaluated fault mask, so forcing one mask to zero does not by
    // itself release `ss_ok`.
    let fault_mask2 = opaque(
        !ct_u8_is_zero_mask(!(any_ok ^ nany))
            | !ct_u8_is_zero_mask(dup_diff)
            | 0u8.wrapping_sub(opaque(cnt_bad))
            | !ct_u8_is_zero_mask(opaque(tok_bad)),
    );
    FoDecision { ok1, any_ok, nany, fault_mask, fault_mask2 }
}

/// Step 8 of [`decaps_core`]: the redundant dual output mux and the infective fallback.
///
/// `out` is driven by the accept selector, `out_b` by the independent reject selector; a
/// single fault on either selector copy makes the outputs disagree, which sets both fault
/// masks. On any detected fault the output is `ss_rej`. Applies the `sel_flip` hook.
///
/// Lean model `foOutput` in `crates/bivine-inlean/src/gauss_jordan_refinement.rs`.
#[inline(always)]
pub fn fo_output(ss_ok: &[u8; 32], ss_rej: &[u8; 32], d: &FoDecision, faults: CoreFaults) -> CoreOutput {
    let mut sel = opaque(d.any_ok);
    if faults.sel_flip {
        sel ^= 0xFF;
    }
    let nsel = opaque(d.nany);
    let mut out = [0u8; 32];
    let mut out_b = [0u8; 32];
    for i in 0..32 {
        out[i] = (ss_ok[i] & sel) | (ss_rej[i] & !sel);
        out_b[i] = (ss_rej[i] & nsel) | (ss_ok[i] & !nsel);
    }
    let mux_bad = opaque(!ct_eq_32(&out, &out_b));
    zeroize_bytes(&mut out_b);
    let fault_mask = opaque(d.fault_mask | 0u8.wrapping_sub(mux_bad as u8));
    let fault_mask2 = opaque(d.fault_mask2 | 0u8.wrapping_sub(opaque(mux_bad) as u8));
    for i in 0..32 {
        // Infective fallback: on any detected fault the output is the implicit-rejection key.
        out[i] = (out[i] & !fault_mask) | (ss_rej[i] & fault_mask);
        out[i] = (out[i] & !fault_mask2) | (ss_rej[i] & fault_mask2);
    }
    CoreOutput { ss: out, fault: (opaque(fault_mask) | opaque(fault_mask2)) != 0 }
}

/// Decapsulate `ct_bytes` (`n*n` canonical bytes, already validated by the caller).
///
/// `tok_bad` is `0xFF` if the caller's own key-binding check failed (bare metal); it is folded
/// into both fault masks so that skipping the caller's early return releases nothing.
/// Scratch lengths: [`core_scratch_fp_len`], [`core_scratch_u32_len`], [`core_scratch_u8_len`].
/// All scratch is wiped before returning.
#[allow(clippy::too_many_arguments)]
pub fn decaps_core<P: PublicPasses>(
    sk: &SkView<'_>,
    ct_bytes: &[u8],
    passes: &P,
    scratch_fp: &mut [Fp],
    scratch_u32: &mut [u32],
    scratch_u8: &mut [u8],
    faults: CoreFaults,
    tok_bad: u8,
) -> CoreOutput {
    let params = sk.params;
    let n = params.n;
    let v = params.v();
    let o = params.o;
    let k = params.k;
    let t = params.kernel_vecs_for_solve();
    let tn = t * n;
    let vo = v * o;
    let oo = o * o;
    let nn = n * n;
    debug_assert_eq!(ct_bytes.len(), nn);

    let mut ss_rej = domain::shake256_32(domain::REJ, params.id, &[sk.pk_hash, sk.s_rej, ct_bytes]);

    let (c_mat, rest) = scratch_fp.split_at_mut(nn);
    let (sl_t, rest) = rest.split_at_mut(vo);
    let (sr_t, rest) = rest.split_at_mut(vo);
    let (t_mat, rest) = rest.split_at_mut(o * n);
    let (y, rest) = rest.split_at_mut(oo);
    let (yt, rest) = rest.split_at_mut(oo);
    let (ns_r, rest) = rest.split_at_mut(t * o);
    let (ns_l, rest) = rest.split_at_mut(t * o);
    let (xs, rest) = rest.split_at_mut(tn);
    let (ys, rest) = rest.split_at_mut(tn);
    let (rhs_r, rest) = rest.split_at_mut(tn);
    let (rhs_l, rest) = rest.split_at_mut(tn);
    let (a_right, rest) = rest.split_at_mut(tn * k);
    let (a_left, rest) = rest.split_at_mut(tn * k);
    let (r_hat1, rest) = rest.split_at_mut(k);
    let (r_hat2, work_fp) = rest.split_at_mut(k);

    for i in 0..nn {
        c_mat[i] = Fp::new_checked(ct_bytes[i]);
    }
    for r in 0..v {
        for c in 0..o {
            sl_t[c * v + r] = sk.s_l[r * o + c];
            sr_t[c * v + r] = sk.s_r[r * o + c];
        }
    }

    // Step 1: Y = O_L^T C O_R = (S_L^T C_top + C_bot) [S_R; I_o]
    {
        let acc_n = &mut scratch_u32[..n];
        for i in 0..o {
            let sl_row = &sl_t[i * v..(i + 1) * v];
            let c_bot = &c_mat[(v + i) * n..(v + i + 1) * n];
            for j in 0..n {
                acc_n[j] = c_bot[j].value() as u32;
            }
            for k_idx in 0..v {
                axpy_u32(acc_n, sl_row[k_idx].value(), &c_mat[k_idx * n..(k_idx + 1) * n]);
            }
            let t_row = &mut t_mat[i * n..(i + 1) * n];
            for j in 0..n {
                t_row[j] = Fp::from_u32(acc_n[j]);
            }
        }
    }
    for i in 0..o {
        let t_row = &t_mat[i * n..(i + 1) * n];
        for j in 0..o {
            let val = dot_fp(&t_row[..v], &sr_t[j * v..(j + 1) * v]) + t_row[v + j];
            y[i * o + j] = val;
            yt[j * o + i] = val;
        }
    }

    // Step 2: t vectors of ker(Y) and of ker(Y^T)
    let has_ker_r = ct_right_nullspace(y, o, o, t, ns_r, work_fp, scratch_u8);
    let has_ker_l = ct_right_nullspace(yt, o, o, t, ns_l, work_fp, scratch_u8);

    // Lift: x_j = O_R w_j, y_j = O_L z_j
    for j in 0..t {
        let w = &ns_r[j * o..(j + 1) * o];
        let x = &mut xs[j * n..(j + 1) * n];
        for row in 0..v {
            x[row] = dot_fp(&sk.s_r[row * o..(row + 1) * o], w);
        }
        x[v..n].copy_from_slice(w);

        let z = &ns_l[j * o..(j + 1) * o];
        let yv = &mut ys[j * n..(j + 1) * n];
        for row in 0..v {
            yv[row] = dot_fp(&sk.s_l[row * o..(row + 1) * o], z);
        }
        yv[v..n].copy_from_slice(z);
    }

    // Right-hand sides: [C x_j] and [y_j^T C]
    {
        let acc_n = &mut scratch_u32[..n];
        for j in 0..t {
            let x = &xs[j * n..(j + 1) * n];
            for row in 0..n {
                rhs_r[j * n + row] = dot_fp(&c_mat[row * n..(row + 1) * n], x);
            }
            let yv = &ys[j * n..(j + 1) * n];
            acc_n.fill(0);
            for row in 0..n {
                axpy_u32(acc_n, yv[row].value(), &c_mat[row * n..(row + 1) * n]);
            }
            for col in 0..n {
                rhs_l[j * n + col] = Fp::from_u32(acc_n[col]);
            }
        }
    }

    // Step 3 (pass 1): both systems in one pass over the public matrices
    passes.pass1(xs, ys, a_right, a_left, work_fp, scratch_u32);

    // Step 4: constant-time solves
    let solve_ok1 = ct_solve_unique(a_right, rhs_r, tn, k, r_hat1, work_fp);
    let solve_ok2 = ct_solve_unique(a_left, rhs_l, tn, k, r_hat2, work_fp);

    // Step 5 (pass 2): sum_i r_hat_b[i] M_i for both branches
    let (acc1, rest_u32) = scratch_u32.split_at_mut(nn);
    let (acc2, _) = rest_u32.split_at_mut(nn);
    passes.pass2(r_hat1, r_hat2, acc1, acc2, work_fp);

    // Step 6: FO re-encryption check for both branches, computed twice per branch.
    // Returns (check A ok-mask, check B ok-mask, rows-A count, columns-B count).
    let verify_branch = |r_hat: &[Fp], acc_sum: &[u32], work_fp: &mut [Fp], abort_a: bool| -> (u8, u8, usize, usize) {
        let nr = n * params.r_e;
        let (u_prime, w_rest) = work_fp.split_at_mut(nr);
        let (v_prime, _) = w_rest.split_at_mut(nr);
        let mut xof_e = domain::shake256(domain::E, params.id);
        xof_e.update(sk.pk_hash);
        for x in r_hat.iter() {
            xof_e.update(&[x.value()]);
        }
        xof_e.squeeze_fp_secret_ct(u_prime);
        xof_e.squeeze_fp_secret_ct(v_prime);

        // Check A: row-major.
        let mut diff: u8 = 0;
        let mut cnt_a = 0usize;
        let rows_a = if abort_a { 0 } else { n };
        for i in 0..rows_a {
            let u_row = &u_prime[i * params.r_e..(i + 1) * params.r_e];
            for j in 0..n {
                let v_row = &v_prime[j * params.r_e..(j + 1) * params.r_e];
                let e_prime_ij = dot_fp(u_row, v_row);
                let e_hat_ij = c_mat[i * n + j] - Fp::from_u32(acc_sum[i * n + j]);
                diff |= e_prime_ij.value() ^ e_hat_ij.value();
            }
            cnt_a = opaque(cnt_a + 1);
        }
        // Check B: independent column-major recomputation with its own accumulator and loop
        // bound, so one loop abort or skipped accumulation cannot make both checks pass.
        let n_b = opaque(params.n);
        let mut diff_b: u8 = 0;
        let mut cnt_b = 0usize;
        for j in 0..n_b {
            let v_row = &v_prime[j * params.r_e..(j + 1) * params.r_e];
            for i in 0..n_b {
                let u_row = &u_prime[i * params.r_e..(i + 1) * params.r_e];
                let e_prime_ij = dot_fp(u_row, v_row);
                let e_hat_ij = c_mat[i * n + j] - Fp::from_u32(acc_sum[i * n + j]);
                diff_b |= e_prime_ij.value() ^ e_hat_ij.value();
            }
            cnt_b = opaque(cnt_b + 1);
        }
        zeroize_fp(u_prime);
        zeroize_fp(v_prime);
        (ct_u8_is_zero_mask(diff), ct_u8_is_zero_mask(diff_b), cnt_a, cnt_b)
    };

    let (fo_ok1, fo_ok1b, c1a, c1b) = verify_branch(r_hat1, acc1, work_fp, faults.fo_a_loop_abort);
    let (fo_ok2, fo_ok2b, c2a, c2b) = verify_branch(r_hat2, acc2, work_fp, false);

    // Precondition copies: one for the accept path, one recomputed for the reject path.
    let pre1a = has_ker_r & solve_ok1;
    let pre2a = has_ker_l & solve_ok2;
    let pre1b = opaque(has_ker_r & solve_ok1);
    let pre2b = opaque(has_ker_l & solve_ok2);
    // Step 7: redundant accept/reject decision (applies the `fo_b_post_flip`, `pre_b_flip`
    // and `any_flip` hooks).
    let d = fo_decide(
        pre1a, pre2a, pre1b, pre2b, fo_ok1, fo_ok1b, fo_ok2, fo_ok2b, c1a, c1b, c2a, c2b, n, tok_bad, faults,
    );

    // Select the winning r_hat into r_hat1 and hash it.
    let ok1_sel = opaque(d.ok1);
    for i in 0..k {
        r_hat1[i] = Fp::ct_select(r_hat1[i], r_hat2[i], ok1_sel);
    }
    let mut xof_ss = domain::shake256(domain::SS, params.id);
    xof_ss.update(sk.pk_hash);
    for x in r_hat1.iter() {
        xof_ss.update(&[x.value()]);
    }
    xof_ss.update(ct_bytes);
    let mut ss_ok = xof_ss.squeeze_32();

    // Step 8: redundant dual mux and infective fallback (applies the `sel_flip` hook).
    let res = fo_output(&ss_ok, &ss_rej, &d, faults);

    zeroize_bytes(&mut ss_rej);
    zeroize_bytes(&mut ss_ok);
    zeroize_fp(scratch_fp);
    zeroize_u32(scratch_u32);
    zeroize_bytes(scratch_u8);
    res
}
