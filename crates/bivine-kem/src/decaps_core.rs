//! The one decapsulation algorithm (SPEC.md, Section 6.4), shared by `kem::decaps`,
//! `kem::decaps_expanded` and `baremetal::decaps_baremetal`.
//!
//! Nothing here allocates: every buffer comes from caller scratch, so the same code runs on
//! bare metal. Callers differ only in how they supply the public matrices `M_0..M_{K-1}`
//! ([`PublicPasses`]): streamed from `pk_seed` one at a time ([`StreamPasses`]), or, in
//! `kem`, streamed with 4-way SHAKE128 across threads or read from a pre-expanded key.
//!
//! Linear algebra is in GF(2^8): sums are XORs into bytes, products go through the
//! constant-time kernels of `simd`. The `3n x K` system of each branch is stored column-major
//! and solved by [`ct_solve_colmajor`] (one prepared multiplier per pivot and column, applied to
//! a whole column, no row moves).
//!
//! The FO decision is computed redundantly (two independent re-encryption checks with loop
//! counters, an independently derived reject selector, two output multiplexers that must
//! agree), and any inconsistency replaces the output with the implicit-rejection key
//! ([`CoreOutput::fault`] reports it). The masked decapsulation in `masked.rs` is a separate
//! pipeline, because every secret value there lives in shares.

use crate::ct::opaque;
use crate::domain;
use crate::field::{Fp, zeroize_bytes, zeroize_fp};
use crate::params::{Params, REJ_SEED_BYTES};
use crate::simd::{self, MulTab, TAB_BYTES, axpy, axpy3_tab, axpy_tab, ct_elim_or_write, ct_select_into, dot_fp};

// ---------------------------------------------------------------------------------------------
// Constant-time linear algebra (the only implementation; `linalg::Matrix` wraps these)
// ---------------------------------------------------------------------------------------------

/// Branchless constant-time right nullspace of the `m x n` matrix `mat` (row-major) over GF(2^8).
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
            piv_row_buf[j] *= inv;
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

    // Free column fc gives the vector v[fc] = 1, v[pc] = a[piv_row(pc), fc] for pivot columns
    // (characteristic 2: no sign).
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
            cur_vec[pc] = Fp::ct_select(val, cur_vec[pc], write_m);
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

// ---------------------------------------------------------------------------------------------
// Column-major Gauss-Jordan
// ---------------------------------------------------------------------------------------------

const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const HI1: u64 = 0x8080_8080_8080_8080;

#[inline(always)]
fn ld64(b: &[u8], i: usize) -> u64 {
    let mut w = [0u8; 8];
    w.copy_from_slice(&b[i..i + 8]);
    u64::from_le_bytes(w)
}

#[inline(always)]
fn st64(b: &mut [u8], i: usize, v: u64) {
    b[i..i + 8].copy_from_slice(&v.to_le_bytes());
}

/// 0x80 in every nonzero byte of `x`.
#[inline(always)]
fn nz80(x: u64) -> u64 {
    (((x & LO7).wrapping_add(LO7)) | x) & HI1
}

/// 0xFF in every byte whose 0x80 bit is set (`b` holds only 0x80 bits). Shift and subtract,
/// no multiply (a 64-bit multiply is `UMULL` on 32-bit Arm, variable-time on Cortex-M3). The
/// barrier on `m << 8` keeps LLVM from folding the pair back into `m * 255`.
#[inline(always)]
fn widen80(b: u64) -> u64 {
    let m = b >> 7;
    opaque(m << 8).wrapping_sub(m)
}

/// Round `m` up to a multiple of 32: the column stride of the column-major systems.
pub const fn pad32(m: usize) -> usize {
    m.div_ceil(32) * 32
}

/// One-hot pick of the first row whose label is free (0xFF) and whose entry in `col` is
/// nonzero; that row gets label `c`. Writes the 0x00/0xFF mask into `pick` and returns 0xFF
/// iff a row was found. Branch-free: the scan carries `found` as a mask.
#[inline(always)]
fn pick_first(col: &[u8], label: &mut [u8], pick: &mut [u8], c: u8) -> u8 {
    let mp = col.len();
    debug_assert!(mp % 8 == 0 && label.len() >= mp && pick.len() >= mp);
    let cb = u64::from_le_bytes([c; 8]); // broadcast without a multiply (UMULL on Cortex-M3)
    let mut found = 0u64;
    for w in (0..mp).step_by(8) {
        let x = ld64(col, w);
        let l = ld64(label, w);
        let cand = nz80(x) & !nz80(!l);
        #[allow(clippy::manual_isolate_lowest_one)] // older toolchains lack the method
        let first = cand & cand.wrapping_neg() & !found;
        found |= opaque(0u64.wrapping_sub((cand | cand.wrapping_neg()) >> 63));
        let pm = widen80(opaque(first));
        st64(pick, w, pm);
        st64(label, w, (l & !pm) | (cb & pm));
    }
    found as u8
}

/// `or_i rhs[i]` over the rows labelled `c` (at most one).
#[inline(always)]
fn select_label(label: &[u8], rhs: &[u8], c: u8) -> u8 {
    let cb = u64::from_le_bytes([c; 8]); // broadcast without a multiply (UMULL on Cortex-M3)
    let mut acc = 0u64;
    for w in (0..rhs.len()).step_by(8) {
        let eq = !nz80(ld64(label, w) ^ cb);
        acc |= ld64(rhs, w) & widen80(eq & HI1);
    }
    acc |= acc >> 32;
    acc |= acc >> 16;
    acc |= acc >> 8;
    acc as u8
}

/// 0xFF iff every row with a free label has a zero entry in `rhs`.
#[inline(always)]
fn free_rows_zero(label: &[u8], rhs: &[u8]) -> u8 {
    let mut bad = 0u64;
    for w in (0..rhs.len()).step_by(8) {
        let free = !nz80(!ld64(label, w)) & HI1;
        bad |= ld64(rhs, w) & widen80(free);
    }
    !opaque((((bad | bad.wrapping_neg()) >> 63) as u8).wrapping_neg())
}

/// `Fp` scratch of [`ct_solve_colmajor`]: `mp + 2 * (k + 1)`.
pub const fn solve_scratch_fp_len(mp: usize, k: usize) -> usize {
    mp + 2 * (k + 1)
}

/// `u8` scratch of [`ct_solve_colmajor`]: `2 * mp`.
pub const fn solve_scratch_u8_len(mp: usize) -> usize {
    2 * mp
}

/// Constant-time solve of the overdetermined system `A x = b`, `A` `m x k` (`k <= 254`), stored
/// column-major with column stride `mp` (a multiple of 8, `m <= mp`): column `j < k` at
/// `a[j*mp..j*mp+m]`, `b` at `a[k*mp..]`, rows `m..mp` zero. Writes `x` (`k`) and returns 0xFF
/// iff `A` has full column rank and the system is consistent. `a` is overwritten.
///
/// No rows move. For each column `c`: the pivot is the first unused row with a nonzero entry,
/// as a one-hot mask (`pick_first`); its value `p` and the pivot-row entries `p_j` of the
/// later columns are masked reductions; then every later column gets
/// `col_j += (p_j / p) * f`, with `f = col_c` except `f = p + 1` at the pivot row, which
/// eliminates column `c` from every other row and normalizes the pivot row in one update
/// (characteristic 2: `-` is `+`). One prepared multiplier per (pivot, column) is applied to a
/// whole column of `mp` rows. The unknown `x_c` is then the right-hand side of the row
/// labelled `c`; the system is consistent iff every unlabelled row has a zero right-hand side.
///
/// Scratch: [`solve_scratch_fp_len`] and [`solve_scratch_u8_len`]; both are wiped.
pub fn ct_solve_colmajor(
    a: &mut [Fp],
    mp: usize,
    m: usize,
    k: usize,
    x: &mut [Fp],
    work_fp: &mut [Fp],
    work_u8: &mut [u8],
) -> u8 {
    assert!(k <= 254 && m <= mp && mp % 8 == 0 && a.len() >= (k + 1) * mp && x.len() >= k);
    let (label, rest) = work_u8.split_at_mut(mp);
    let (pick, _) = rest.split_at_mut(mp);
    let (fcol, rest) = work_fp.split_at_mut(mp);
    let (prow, rest) = rest.split_at_mut(k + 1);
    let (coef, _) = rest.split_at_mut(k + 1);
    label.fill(0xFF);
    let mut full = 0xFFu8;
    for c in 0..k {
        let (done, rest) = a.split_at_mut((c + 1) * mp);
        let colc = &done[c * mp..];
        full &= pick_first(Fp::slice_as_bytes(colc), label, pick, c as u8);
        let p = simd::and_or(colc, pick);
        let inv = Fp::new(p).inv(); // 0 if no pivot: then every update below is zero
        let fix = p ^ 1;
        for i in 0..mp {
            let v = colc[i].value();
            fcol[i] = Fp::new(v ^ (pick[i] & (v ^ fix)));
        }
        let nj = k - c; // columns c+1 ..= k (the last one is b)
        let rest = &mut rest[..nj * mp];
        for jj in 0..nj {
            prow[jj] = Fp::new(simd::and_or(&rest[jj * mp..(jj + 1) * mp], pick));
        }
        for jj in 0..nj {
            coef[jj] = prow[jj] * inv;
        }
        for jj in 0..nj {
            // Indexed, not `chunks_exact_mut(mp)`: that divides by `mp` (no hardware division).
            axpy(&mut rest[jj * mp..(jj + 1) * mp], coef[jj], fcol);
        }
    }
    let rhs = Fp::slice_as_bytes(&a[k * mp..(k + 1) * mp]);
    let consistent = free_rows_zero(label, rhs);
    for c in 0..k {
        x[c] = Fp::new(select_label(label, rhs, c as u8));
    }
    zeroize_bytes(label);
    zeroize_bytes(pick);
    zeroize_fp(fcol);
    zeroize_fp(prow);
    zeroize_fp(coef);
    full & consistent
}

/// `Fp` scratch of [`ct_solve_unique`]: the column-major copy plus the solver's scratch.
pub const fn solve_unique_scratch_fp_len(m: usize, k: usize) -> usize {
    let mp = pad32(m);
    (k + 1) * mp + solve_scratch_fp_len(mp, k)
}

/// Constant-time solver for the overdetermined system `A x = b` with `A` `m x k` row-major
/// (`m >= k`, `k <= 254`): copies it column-major and runs [`ct_solve_colmajor`]. Writes `x`
/// (`k`) and returns `0xFF` iff `A` has full column rank and the system is consistent.
///
/// Scratch: `work_fp >= solve_unique_scratch_fp_len(m, k)`, `work_u8 >= 2 * pad32(m)`.
pub fn ct_solve_unique(
    a_in: &[Fp],
    b_in: &[Fp],
    m: usize,
    k: usize,
    x_out: &mut [Fp],
    work_fp: &mut [Fp],
    work_u8: &mut [u8],
) -> u8 {
    debug_assert!(m >= k);
    let mp = pad32(m);
    let (a, rest) = work_fp.split_at_mut((k + 1) * mp);
    a.fill(Fp::ZERO);
    if m > 0 && k > 0 {
        simd::transpose(a_in, m, k, k, a, mp);
    }
    a[k * mp..k * mp + m].copy_from_slice(&b_in[..m]);
    let ok = ct_solve_colmajor(a, mp, m, k, x_out, rest, work_u8);
    zeroize_fp(a);
    ok
}

// ---------------------------------------------------------------------------------------------
// Public matrices
// ---------------------------------------------------------------------------------------------

/// How decapsulation reads the public matrices `M_i = [[L_i, P_i], [Q_i, R_i]]`.
pub trait PublicPasses {
    /// Pass 1. For every `i` in `0..K`, column `i` of `a_right` (column-major, stride `mp`) gets
    /// `[M_i x_0; ...; M_i x_{t-1}]` in its first `t*n` rows, and column `i` of `a_left` gets
    /// `[y_0^T M_i; ...; y_{t-1}^T M_i]`. `xs`, `ys` hold `t` vectors of length `n`, and
    /// `ytabs[j*n + row]` is `ys[j*n + row]` prepared ([`MulTab`]). Rows `t*n..mp` are left as
    /// they are (zero).
    #[allow(clippy::too_many_arguments)]
    fn pass1(&self, xs: &[Fp], ys: &[Fp], ytabs: &[MulTab], a_right: &mut [Fp], a_left: &mut [Fp], mp: usize, work_fp: &mut [Fp]);

    /// Pass 2. Overwrite `acc1` with `sum_i r1[i] M_i` and `acc2` with `sum_i r2[i] M_i`
    /// (`n*n` each, row-major).
    fn pass2(&self, r1: &[Fp], r2: &[Fp], acc1: &mut [Fp], acc2: &mut [Fp], work_fp: &mut [Fp]);
}

/// `Fp` scratch the streaming passes need: one set of blocks `L, P, Q, R`.
#[inline]
pub const fn block_scratch_len(params: Params) -> usize {
    let v = params.v();
    let o = params.o;
    v * v + 2 * v * o + o * o
}

/// Pass-1 columns of one public matrix given as blocks: writes `col_r` and `col_l` (`t*n`
/// each; `t = 3`). Right: `M_i x_j` row by row as dot products. Left: `y_j^T M_i` as the
/// rows of `M_i` times the prepared entries of the three `y_j` (one pass over each row).
#[allow(clippy::too_many_arguments)]
pub fn columns_from_blocks(
    params: Params,
    l: &[Fp],
    p: &[Fp],
    q: &[Fp],
    r: &[Fp],
    xs: &[Fp],
    ytabs: &[MulTab],
    col_r: &mut [Fp],
    col_l: &mut [Fp],
) {
    let n = params.n;
    let v = params.v();
    let o = params.o;
    debug_assert_eq!(params.kernel_vecs_for_solve(), 3);
    for j in 0..3 {
        let x = &xs[j * n..(j + 1) * n];
        let (x_top, x_bot) = x.split_at(v);
        for row in 0..v {
            col_r[j * n + row] = dot_fp(&l[row * v..(row + 1) * v], x_top) + dot_fp(&p[row * o..(row + 1) * o], x_bot);
        }
        for row in 0..o {
            col_r[j * n + v + row] = dot_fp(&q[row * v..(row + 1) * v], x_top) + dot_fp(&r[row * o..(row + 1) * o], x_bot);
        }
    }
    col_l[..3 * n].fill(Fp::ZERO);
    let (d0, rest) = col_l.split_at_mut(n);
    let (d1, rest) = rest.split_at_mut(n);
    let d2 = &mut rest[..n];
    for row in 0..n {
        let t3 = [&ytabs[row], &ytabs[n + row], &ytabs[2 * n + row]];
        let (left, right) = if row < v {
            (&l[row * v..(row + 1) * v], &p[row * o..(row + 1) * o])
        } else {
            let rr = row - v;
            (&q[rr * v..(rr + 1) * v], &r[rr * o..(rr + 1) * o])
        };
        axpy3_tab(&mut d0[..v], &mut d1[..v], &mut d2[..v], t3, left);
        axpy3_tab(&mut d0[v..], &mut d1[v..], &mut d2[v..], t3, right);
    }
}

/// Pass-1 columns of one full `n x n` public matrix `mi`.
pub fn columns_from_full(params: Params, mi: &[Fp], xs: &[Fp], ytabs: &[MulTab], col_r: &mut [Fp], col_l: &mut [Fp]) {
    let n = params.n;
    for j in 0..3 {
        let x = &xs[j * n..(j + 1) * n];
        for row in 0..n {
            col_r[j * n + row] = dot_fp(&mi[row * n..(row + 1) * n], x);
        }
    }
    col_l[..3 * n].fill(Fp::ZERO);
    let (d0, rest) = col_l.split_at_mut(n);
    let (d1, rest) = rest.split_at_mut(n);
    let d2 = &mut rest[..n];
    for row in 0..n {
        let t3 = [&ytabs[row], &ytabs[n + row], &ytabs[2 * n + row]];
        axpy3_tab(d0, d1, d2, t3, &mi[row * n..(row + 1) * n]);
    }
}

/// `acc += c * M` for one public matrix given as blocks (`acc` is `n x n` row-major).
pub fn accumulate_blocks_one(params: Params, l: &[Fp], p: &[Fp], q: &[Fp], r: &[Fp], t: &MulTab, acc: &mut [Fp]) {
    let n = params.n;
    let v = params.v();
    let o = params.o;
    for row in 0..v {
        let d = &mut acc[row * n..(row + 1) * n];
        axpy_tab(&mut d[..v], t, &l[row * v..(row + 1) * v]);
        axpy_tab(&mut d[v..], t, &p[row * o..(row + 1) * o]);
    }
    for row in 0..o {
        let d = &mut acc[(v + row) * n..(v + row + 1) * n];
        axpy_tab(&mut d[..v], t, &q[row * v..(row + 1) * v]);
        axpy_tab(&mut d[v..], t, &r[row * o..(row + 1) * o]);
    }
}

/// Pass-2 accumulation of one public matrix given as blocks: `acc1 += c1 * M_i`, `acc2 += c2 * M_i`.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_blocks(params: Params, l: &[Fp], p: &[Fp], q: &[Fp], r: &[Fp], c1: Fp, c2: Fp, acc1: &mut [Fp], acc2: &mut [Fp]) {
    let (mut t1, mut t2) = (MulTab::new(c1), MulTab::new(c2));
    accumulate_blocks_one(params, l, p, q, r, &t1, acc1);
    accumulate_blocks_one(params, l, p, q, r, &t2, acc2);
    t1.zeroize();
    t2.zeroize();
}

/// Expand `L_i, P_i, Q_i` from `pk_seed` with SHAKE128 (one lane).
pub fn expand_blocks(params: Params, pk_seed: &[u8; 32], idx: usize, l: &mut [Fp], p: &mut [Fp], q: &mut [Fp]) {
    let mut xof = domain::shake128(domain::PUB, params.id);
    xof.update(pk_seed);
    xof.update(&(idx as u32).to_le_bytes());
    xof.squeeze_fp(l);
    xof.squeeze_fp(p);
    xof.squeeze_fp(q);
}

/// `R_0..R_{K-1}` of a public key (`K * o * o` elements, e.g. the tail of `pk_bytes` viewed
/// with [`Fp::slice_from_bytes`]).
pub type RBlocks<'a> = &'a [Fp];

/// Single-lane, single-thread streaming passes (no allocation).
pub struct StreamPasses<'a> {
    pub params: Params,
    pub pk_seed: &'a [u8; 32],
    pub r_blocks: RBlocks<'a>,
}

impl PublicPasses for StreamPasses<'_> {
    fn pass1(&self, xs: &[Fp], _ys: &[Fp], ytabs: &[MulTab], a_right: &mut [Fp], a_left: &mut [Fp], mp: usize, work_fp: &mut [Fp]) {
        let params = self.params;
        let (n, v, o, k) = (params.n, params.v(), params.o, params.k);
        let tn = params.kernel_vecs_for_solve() * n;
        let oo = o * o;
        let (l, rest) = work_fp.split_at_mut(v * v);
        let (p, rest) = rest.split_at_mut(v * o);
        let (q, _) = rest.split_at_mut(o * v);
        for idx in 0..k {
            expand_blocks(params, self.pk_seed, idx, l, p, q);
            let r = &self.r_blocks[idx * oo..(idx + 1) * oo];
            columns_from_blocks(
                params,
                l,
                p,
                q,
                r,
                xs,
                ytabs,
                &mut a_right[idx * mp..idx * mp + tn],
                &mut a_left[idx * mp..idx * mp + tn],
            );
        }
    }

    fn pass2(&self, r1: &[Fp], r2: &[Fp], acc1: &mut [Fp], acc2: &mut [Fp], work_fp: &mut [Fp]) {
        let params = self.params;
        let (v, o) = (params.v(), params.o);
        let oo = o * o;
        let (l, rest) = work_fp.split_at_mut(v * v);
        let (p, rest) = rest.split_at_mut(v * o);
        let (q, _) = rest.split_at_mut(o * v);
        acc1.fill(Fp::ZERO);
        acc2.fill(Fp::ZERO);
        for idx in 0..params.k {
            expand_blocks(params, self.pk_seed, idx, l, p, q);
            let r = &self.r_blocks[idx * oo..(idx + 1) * oo];
            accumulate_blocks(params, l, p, q, r, r1[idx], r2[idx], acc1, acc2);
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

/// Column stride of the decapsulation systems: `pad32(3n)`.
#[inline]
pub const fn system_stride(params: Params) -> usize {
    pad32(params.kernel_vecs_for_solve() * params.n)
}

/// `Fp` scratch needed by [`decaps_core`] (any [`PublicPasses`] implementation).
pub const fn core_scratch_fp_len(params: Params) -> usize {
    let n = params.n;
    let v = params.v();
    let o = params.o;
    let k = params.k;
    let t = params.kernel_vecs_for_solve();
    let tn = t * n;
    let mp = system_stride(params);
    let nr = n * params.r_e;
    let base = 2 * v * o + o * n + 2 * o * o + 2 * t * o + 2 * tn + tn * TAB_BYTES + 2 * (k + 1) * mp + 2 * k + 2 * n * n;
    let w_null = o * o + 2 * o;
    let w_pass = block_scratch_len(params);
    let w_solve = solve_scratch_fp_len(mp, k);
    let w_fo = 4 * nr + n;
    let a = if w_null > w_pass { w_null } else { w_pass };
    let b = if w_solve > w_fo { w_solve } else { w_fo };
    base + if a > b { a } else { b }
}

/// `u8` scratch needed by [`decaps_core`]: the larger of the nullspace's `o*o + 2*o + t` and
/// the solver's `2 * mp`.
pub const fn core_scratch_u8_len(params: Params) -> usize {
    let o = params.o;
    let null = o * o + 2 * o + params.kernel_vecs_for_solve();
    let solve = solve_scratch_u8_len(system_stride(params));
    if null > solve { null } else { solve }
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

/// Decapsulate `ct_bytes` (`n*n` bytes; every byte is a field element).
///
/// `tok_bad` is `0xFF` if the caller's own key-binding check failed (bare metal); it is folded
/// into both fault masks so that skipping the caller's early return releases nothing.
/// Scratch lengths: [`core_scratch_fp_len`], [`core_scratch_u8_len`]. All scratch is wiped
/// before returning.
#[allow(clippy::too_many_arguments)]
pub fn decaps_core<P: PublicPasses>(
    sk: &SkView<'_>,
    ct_bytes: &[u8],
    passes: &P,
    scratch_fp: &mut [Fp],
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
    let mp = system_stride(params);
    debug_assert_eq!(t, 3);
    assert_eq!(ct_bytes.len(), nn);
    let c_mat = Fp::slice_from_bytes(ct_bytes);

    let mut ss_rej = domain::shake256_32(domain::REJ, params.id, &[sk.pk_hash, sk.s_rej, ct_bytes]);

    let (sl_t, rest) = scratch_fp.split_at_mut(vo);
    let (sr_t, rest) = rest.split_at_mut(vo);
    let (t_mat, rest) = rest.split_at_mut(o * n);
    let (y, rest) = rest.split_at_mut(oo);
    let (yt, rest) = rest.split_at_mut(oo);
    let (ns_r, rest) = rest.split_at_mut(t * o);
    let (ns_l, rest) = rest.split_at_mut(t * o);
    let (xs, rest) = rest.split_at_mut(tn);
    let (ys, rest) = rest.split_at_mut(tn);
    let (ytab_buf, rest) = rest.split_at_mut(tn * TAB_BYTES);
    let (a_right, rest) = rest.split_at_mut((k + 1) * mp);
    let (a_left, rest) = rest.split_at_mut((k + 1) * mp);
    let (r_hat1, rest) = rest.split_at_mut(k);
    let (r_hat2, rest) = rest.split_at_mut(k);
    let (acc1, rest) = rest.split_at_mut(nn);
    let (acc2, work_fp) = rest.split_at_mut(nn);

    simd::transpose(sk.s_l, v, o, o, sl_t, v);
    simd::transpose(sk.s_r, v, o, o, sr_t, v);

    // Step 1: T = S_L^T C_top + C_bot (o x n), row i = C_bot[i,:] + sum_kk S_L[kk,i] C[kk,:]
    for i in 0..o {
        let t_row = &mut t_mat[i * n..(i + 1) * n];
        t_row.copy_from_slice(&c_mat[(v + i) * n..(v + i + 1) * n]);
        for kk in 0..v {
            axpy(t_row, sl_t[i * v + kk], &c_mat[kk * n..(kk + 1) * n]);
        }
    }
    // Y = T [S_R; I_o] (o x o): row i = T[i, v..] + sum_kk T[i,kk] S_R[kk,:]
    for i in 0..o {
        let t_row = &t_mat[i * n..(i + 1) * n];
        let y_row = &mut y[i * o..(i + 1) * o];
        y_row.copy_from_slice(&t_row[v..]);
        for kk in 0..v {
            axpy(y_row, t_row[kk], &sk.s_r[kk * o..(kk + 1) * o]);
        }
    }
    simd::transpose(y, o, o, o, yt, o);

    // Step 2: t vectors of ker(Y) and of ker(Y^T)
    let has_ker_r = ct_right_nullspace(y, o, o, t, ns_r, work_fp, scratch_u8);
    let has_ker_l = ct_right_nullspace(yt, o, o, t, ns_l, work_fp, scratch_u8);

    // Lift: x_j = O_R w_j = [S_R w_j; w_j], y_j = O_L z_j (columns of S_R, S_L times entries)
    for j in 0..t {
        let w = &ns_r[j * o..(j + 1) * o];
        let x = &mut xs[j * n..(j + 1) * n];
        x[..v].fill(Fp::ZERO);
        for c in 0..o {
            axpy(&mut x[..v], w[c], &sr_t[c * v..(c + 1) * v]);
        }
        x[v..n].copy_from_slice(w);

        let z = &ns_l[j * o..(j + 1) * o];
        let yv = &mut ys[j * n..(j + 1) * n];
        yv[..v].fill(Fp::ZERO);
        for c in 0..o {
            axpy(&mut yv[..v], z[c], &sl_t[c * v..(c + 1) * v]);
        }
        yv[v..n].copy_from_slice(z);
    }
    let ytabs = simd::tabs_in(ytab_buf);
    simd::mul_tabs(ys, ytabs);

    // Right-hand sides (column K of each system): [C x_j] and [y_j^T C]
    a_right.fill(Fp::ZERO);
    a_left.fill(Fp::ZERO);
    {
        let rhs_r = &mut a_right[k * mp..k * mp + tn];
        for j in 0..t {
            let x = &xs[j * n..(j + 1) * n];
            for row in 0..n {
                rhs_r[j * n + row] = dot_fp(&c_mat[row * n..(row + 1) * n], x);
            }
        }
        let rhs_l = &mut a_left[k * mp..k * mp + tn];
        let (d0, rest) = rhs_l.split_at_mut(n);
        let (d1, d2) = rest.split_at_mut(n);
        for row in 0..n {
            axpy3_tab(d0, d1, d2, [&ytabs[row], &ytabs[n + row], &ytabs[2 * n + row]], &c_mat[row * n..(row + 1) * n]);
        }
    }

    // Step 3 (pass 1): both systems in one pass over the public matrices
    passes.pass1(xs, ys, ytabs, a_right, a_left, mp, work_fp);

    // Step 4: constant-time column-major solves
    let solve_ok1 = ct_solve_colmajor(a_right, mp, tn, k, r_hat1, work_fp, scratch_u8);
    let solve_ok2 = ct_solve_colmajor(a_left, mp, tn, k, r_hat2, work_fp, scratch_u8);

    // Step 5 (pass 2): sum_i r_hat_b[i] M_i for both branches
    passes.pass2(r_hat1, r_hat2, acc1, acc2, work_fp);

    // Step 6: FO re-encryption check for both branches, computed twice per branch.
    // E' = U' V'^T against E_hat = C - sum_i r_hat[i] M_i. Check A builds E' row by row
    // (rows of V'^T times the entries of a row of U'), check B column by column (rows of U'^T
    // times the entries of a row of V'), each with its own E_hat entries, accumulator and loop
    // bound. Returns (check A ok-mask, check B ok-mask, rows-A count, columns-B count).
    let verify_branch = |r_hat: &[Fp], acc_sum: &[Fp], work_fp: &mut [Fp], abort_a: bool| -> (u8, u8, usize, usize) {
        let re = params.r_e;
        let nr = n * re;
        let (u_prime, w_rest) = work_fp.split_at_mut(nr);
        let (v_prime, w_rest) = w_rest.split_at_mut(nr);
        let (ut, w_rest) = w_rest.split_at_mut(nr);
        let (vt, w_rest) = w_rest.split_at_mut(nr);
        let (row, _) = w_rest.split_at_mut(n);
        let mut xof_e = domain::shake256(domain::E, params.id);
        xof_e.update(sk.pk_hash);
        xof_e.update(Fp::slice_as_bytes(r_hat));
        xof_e.squeeze_fp(u_prime);
        xof_e.squeeze_fp(v_prime);
        simd::transpose(u_prime, n, re, re, ut, n);
        simd::transpose(v_prime, n, re, re, vt, n);

        // Check A: row-major.
        let mut diff: u8 = 0;
        let mut cnt_a = 0usize;
        let rows_a = if abort_a { 0 } else { n };
        for i in 0..rows_a {
            for jj in 0..n {
                row[jj] = c_mat[i * n + jj] - acc_sum[i * n + jj];
            }
            for l in 0..re {
                axpy(row, u_prime[i * re + l], &vt[l * n..(l + 1) * n]);
            }
            diff |= simd::or_all(row);
            cnt_a = opaque(cnt_a + 1);
        }
        // Check B: independent column-major recomputation with its own accumulator and loop
        // bound, so one loop abort or skipped accumulation cannot make both checks pass.
        let n_b = opaque(params.n);
        let mut diff_b: u8 = 0;
        let mut cnt_b = 0usize;
        for j in 0..n_b {
            for ii in 0..n {
                row[ii] = c_mat[ii * n + j] - acc_sum[ii * n + j];
            }
            for l in 0..re {
                axpy(row, v_prime[j * re + l], &ut[l * n..(l + 1) * n]);
            }
            diff_b |= simd::or_all(row);
            cnt_b = opaque(cnt_b + 1);
        }
        zeroize_fp(u_prime);
        zeroize_fp(v_prime);
        zeroize_fp(ut);
        zeroize_fp(vt);
        zeroize_fp(row);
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
    xof_ss.update(Fp::slice_as_bytes(r_hat1));
    xof_ss.update(ct_bytes);
    let mut ss_ok = xof_ss.squeeze_32();

    // Step 8: redundant dual mux and infective fallback (applies the `sel_flip` hook).
    let res = fo_output(&ss_ok, &ss_rej, &d, faults);

    zeroize_bytes(&mut ss_rej);
    zeroize_bytes(&mut ss_ok);
    zeroize_fp(scratch_fp);
    zeroize_bytes(scratch_u8);
    res
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::linalg::Matrix;
    use alloc::vec;
    use alloc::vec::Vec;

    /// Deterministic test stream; `density` of 256 keeps that fraction of entries nonzero, so
    /// sparse systems exercise pivots below the first row and empty columns.
    fn stream(tag: &[u8], len: usize, density: u16) -> Vec<Fp> {
        let mut xof = crate::xof::Shake256::new();
        xof.update(tag);
        let mut raw = vec![0u8; 2 * len];
        xof.squeeze(&mut raw);
        (0..len).map(|i| if (raw[2 * i] as u16) < density { Fp::new(raw[2 * i + 1]) } else { Fp::ZERO }).collect()
    }

    fn solve_ct(a: &Matrix, b: &[Fp]) -> (Vec<Fp>, u8) {
        let (m, k) = (a.rows(), a.cols());
        let mut x = vec![Fp::ZERO; k];
        let mut wf = vec![Fp::ZERO; solve_unique_scratch_fp_len(m, k)];
        let mut wu = vec![0u8; solve_scratch_u8_len(pad32(m))];
        let ok = ct_solve_unique(a.data(), b, m, k, &mut x, &mut wf, &mut wu);
        assert!(wf.iter().all(|&v| v == Fp::ZERO) && wu.iter().all(|&v| v == 0), "scratch must be wiped");
        (x, ok)
    }

    /// The column-major constant-time solve agrees with the variable-time reference on dense,
    /// sparse, rank-deficient and inconsistent systems of many shapes (including `m` not a
    /// multiple of 32, so the zero padding rows are exercised).
    #[test]
    fn test_ct_solve_colmajor_matches_reference() {
        let mut cases = 0;
        for &(m, k) in &[(1usize, 1usize), (5, 3), (31, 7), (32, 32), (33, 17), (60, 20), (90, 41), (156, 52)] {
            for &density in &[256u16, 64, 16] {
                for trial in 0..6u8 {
                    let tag = [m as u8, k as u8, density as u8, trial];
                    let mut a = Matrix::from_vec(m, k, stream(&tag, m * k, density));
                    // Trial 4: duplicate a column (rank deficient); trial 5: zero a column.
                    if trial == 4 && k > 1 {
                        for r in 0..m {
                            let v = a.get(r, 0);
                            a.set(r, k - 1, v);
                        }
                    }
                    if trial == 5 {
                        for r in 0..m {
                            a.set(r, k / 2, Fp::ZERO);
                        }
                    }
                    let x_true = stream(&[tag[0], tag[1], tag[2], tag[3], 1], k, 256);
                    let mut b = a.mul(&Matrix::from_vec(k, 1, x_true.clone())).data().to_vec();
                    // Odd trials: perturb one right-hand side (inconsistent when m > rank).
                    if trial % 2 == 1 {
                        b[m - 1] += Fp::ONE;
                    }
                    let reference = Matrix::solve_unique(&a, &b);
                    let (x, ok) = solve_ct(&a, &b);
                    match reference {
                        Some(xr) => {
                            assert_eq!(ok, 0xFF, "m={m} k={k} d={density} t={trial}");
                            assert_eq!(x, xr, "m={m} k={k} d={density} t={trial}");
                        }
                        None => assert_eq!(ok, 0x00, "m={m} k={k} d={density} t={trial}"),
                    }
                    cases += 1;
                }
            }
        }
        assert!(cases > 100);
    }

    /// `ct_right_nullspace` returns vectors in the kernel, the first `t` of the RREF basis, and
    /// the right "has kernel" bit.
    #[test]
    fn test_ct_right_nullspace() {
        for &(m, n, rank) in &[(10usize, 10usize, 7usize), (10, 10, 10), (12, 12, 11), (8, 8, 0)] {
            let left = Matrix::from_vec(m, rank, stream(&[m as u8, rank as u8, 1], m * rank, 256));
            let right = Matrix::from_vec(rank, n, stream(&[m as u8, rank as u8, 2], rank * n, 256));
            let a = if rank == 0 { Matrix::zeros(m, n) } else { left.mul(&right) };
            let t = 3;
            let (vecs, has) = a.ct_right_nullspace_fixed(t);
            let nullity = n - a.rank();
            assert_eq!(has, if nullity > 0 { 0xFF } else { 0 });
            let reference = a.right_nullspace();
            for (s, v) in vecs.iter().enumerate() {
                let av = a.mul(&Matrix::from_vec(n, 1, v.clone()));
                assert!(av.data().iter().all(|&e| e == Fp::ZERO), "vector {s} not in the kernel");
                if s < reference.len() {
                    assert_eq!(v, &reference[s], "vector {s} differs from the RREF basis");
                } else {
                    assert!(v.iter().all(|&e| e == Fp::ZERO), "slot {s} beyond the nullity must be zero");
                }
            }
        }
    }

    /// SWAR helpers of the solver: exhaustive over byte patterns in every lane position.
    #[test]
    fn test_solver_swar_helpers() {
        for x in 0..=255u8 {
            for lane in 0..8 {
                let w = (x as u64) << (8 * lane);
                let nz = nz80(w);
                assert_eq!(nz, if x != 0 { 0x80u64 << (8 * lane) } else { 0 });
                assert_eq!(widen80(nz), if x != 0 { 0xFFu64 << (8 * lane) } else { 0 });
            }
        }
        assert_eq!(pad32(0), 0);
        assert_eq!(pad32(1), 32);
        assert_eq!(pad32(32), 32);
        assert_eq!(pad32(156), 160);
    }
}
