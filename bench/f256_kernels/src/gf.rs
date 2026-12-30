//! GF(2^8) mod 0x11B: the backend trait shared by the NEON, PSHUFB and GFNI kernels, the
//! portable constant-time helpers, and the generic constant-time linear algebra used by the
//! end-to-end skeleton (`e2e.rs`) and the Gauss-Jordan rows of the kernel benchmark.
//!
//! Constant time: no branch and no memory index depends on field data. Pivot choices are
//! one-hot masks computed with SWAR arithmetic on 64-bit words; table "lookups" are register
//! shuffles (`tbl`, `pshufb`) or `gf2p8mulb`.

#![allow(clippy::needless_range_loop)]

use bivine_kem::ct::opaque;

// ---------------------------------------------------------------- scalar constant-time helpers
// Every mask made from a bit (`0u8.wrapping_sub(bit)`, `-(x >> 63)`) goes through `opaque`
// itself. LLVM rewrites `a & mask(bit)` as `select(bit, a, 0)`, and its select optimization
// may then turn the select into a branch on the bit: on aarch64-unknown-linux-gnu it compiled
// `mul_ct` and the portable `madd` to one `tbz` per bit of the data (found by rule E of
// scripts/ct_audit.py). A barrier on an input (`opaque(b)`) hides its value but not the
// select; a barrier on the mask hides that it is 0 or all-ones.

/// `x * v mod 0x11B` (branch-free).
#[inline(always)]
pub fn xtime(v: u8) -> u8 {
    (v << 1) ^ (0x1B & opaque(0u8.wrapping_sub(v >> 7)))
}

/// Constant-time scalar product in GF(2^8): eight masked shift-and-add steps, MSB first.
#[inline(always)]
pub fn mul_ct(a: u8, b: u8) -> u8 {
    let mut p = 0u8;
    for i in (0..8).rev() {
        p = xtime(p);
        p ^= a & opaque(0u8.wrapping_sub((b >> i) & 1));
    }
    p
}

/// Constant-time inverse `a^254` (fixed square-and-multiply chain); `inv_ct(0) == 0`.
#[inline]
pub fn inv_ct(a: u8) -> u8 {
    // 254 = 0b1111_1110: a^2 * a^4 * ... * a^128
    let mut sq = mul_ct(a, a); // a^2
    let mut acc = sq;
    for _ in 0..6 {
        sq = mul_ct(sq, sq);
        acc = mul_ct(acc, sq);
    }
    acc
}

// ---------------------------------------------------------------- backend trait
/// One GF(2^8) kernel family. `Tab` is a multiplier prepared for repeated use: two 16-entry
/// nibble tables (TBL, PSHUFB) or the broadcast scalar (GFNI). Every slice kernel accepts any
/// length; the vector tails use overlapping full vectors where the length allows.
pub trait GfOps {
    /// Name printed in the tables.
    const NAME: &'static str;
    /// `true` if variable x variable products are cheap (PMULL, GFNI): the skeleton then uses
    /// dot products where the F_251 code does; otherwise it restructures them into scalar x
    /// vector form (transposes and precomputed tables).
    const NATIVE_VV: bool;
    type Tab: Copy;

    /// Prepare the multiplier `c`.
    unsafe fn tab(c: u8) -> Self::Tab;
    /// Prepare the multipliers `cs[j]` into `out[j]` (backends may batch the work).
    #[inline(always)]
    unsafe fn tabs(cs: &[u8], out: &mut [Self::Tab]) {
        for (o, &c) in out.iter_mut().zip(cs) {
            *o = unsafe { Self::tab(c) };
        }
    }
    /// `dst[j] ^= c * src[j]`.
    unsafe fn madd(dst: &mut [u8], t: Self::Tab, src: &[u8]);
    /// `d[i][j] ^= c_i * src[j]` for three multipliers sharing one source (equal lengths).
    #[inline(always)]
    unsafe fn madd3(d0: &mut [u8], d1: &mut [u8], d2: &mut [u8], t: [Self::Tab; 3], src: &[u8]) {
        unsafe {
            Self::madd(d0, t[0], src);
            Self::madd(d1, t[1], src);
            Self::madd(d2, t[2], src);
        }
    }
    /// `dst[j] = c * src[j]`.
    unsafe fn mul(dst: &mut [u8], t: Self::Tab, src: &[u8]);
    /// `[xor_j a[j]*b0[j], xor_j a[j]*b1[j], xor_j a[j]*b2[j]]` (used only if `NATIVE_VV`).
    #[inline(always)]
    unsafe fn dot3(a: &[u8], b0: &[u8], b1: &[u8], b2: &[u8]) -> [u8; 3] {
        let mut r = [0u8; 3];
        for (j, &x) in a.iter().enumerate() {
            r[0] ^= mul_ct(x, b0[j]);
            r[1] ^= mul_ct(x, b1[j]);
            r[2] ^= mul_ct(x, b2[j]);
        }
        r
    }
    /// `dst` (cols x rows, stride `ds`) = transpose of `src` (rows x cols, stride `ss`).
    #[inline(always)]
    unsafe fn transpose(src: &[u8], rows: usize, cols: usize, ss: usize, dst: &mut [u8], ds: usize) {
        transpose(src, rows, cols, ss, dst, ds)
    }
    /// `or_j (a[j] & m[j])` (one-hot row extraction; lengths are multiples of 32).
    #[inline(always)]
    unsafe fn and_or(a: &[u8], m: &[u8]) -> u8 {
        let mut acc = 0u8;
        for (&x, &y) in a.iter().zip(m) {
            acc |= x & y;
        }
        acc
    }
}

// ---------------------------------------------------------------- portable backend
/// Scalar constant-time backend (other targets, x86 without AVX2, and the reference for tests).
/// `Tab` holds `c * x^i` for `i = 0..8`.
pub struct Portable;

impl GfOps for Portable {
    const NAME: &'static str = "portable scalar";
    const NATIVE_VV: bool = false;
    type Tab = [u8; 8];

    #[inline(always)]
    unsafe fn tab(c: u8) -> [u8; 8] {
        let mut t = [0u8; 8];
        let mut v = c;
        for e in t.iter_mut() {
            *e = v;
            v = xtime(v);
        }
        t
    }

    #[inline(always)]
    unsafe fn madd(dst: &mut [u8], t: [u8; 8], src: &[u8]) {
        assert_eq!(dst.len(), src.len());
        for (d, &s) in dst.iter_mut().zip(src) {
            let mut p = 0u8;
            for (i, &ti) in t.iter().enumerate() {
                p ^= ti & opaque(0u8.wrapping_sub((s >> i) & 1));
            }
            *d ^= p;
        }
    }

    #[inline(always)]
    unsafe fn mul(dst: &mut [u8], t: [u8; 8], src: &[u8]) {
        dst.fill(0);
        unsafe { Self::madd(dst, t, src) }
    }
}

// ---------------------------------------------------------------- generic field for the solver
/// What the column-major Gauss-Jordan needs from a field. Implemented for every GF(2^8)
/// backend (`Gf<B>`) and for F_251 with the production `ct_row_elim` kernel (`e2e::F251Col`).
pub trait ColField {
    type Tab: Copy;
    /// Prepare the column factors `cs[j]`.
    unsafe fn tabs(cs: &[u8], out: &mut [Self::Tab]);
    /// `col[i] -= c * f[i]`.
    unsafe fn update(col: &mut [u8], t: Self::Tab, f: &[u8]);
    /// `or_i (a[i] & m[i])`.
    unsafe fn and_or(a: &[u8], m: &[u8]) -> u8;
    /// `dst[j] = c * src[j]` (scales the pivot row; short).
    unsafe fn scale(dst: &mut [u8], c: u8, src: &[u8]);
    /// Constant-time inverse, `inv(0) == 0`.
    fn inv(a: u8) -> u8;
    /// `p - 1`: the factor at the pivot row that turns the pivot entry `p` into 1.
    fn pivot_fix(p: u8) -> u8;
}

/// GF(2^8) through a `GfOps` backend.
pub struct Gf<B>(core::marker::PhantomData<B>);

impl<B: GfOps> ColField for Gf<B> {
    type Tab = B::Tab;
    #[inline(always)]
    unsafe fn tabs(cs: &[u8], out: &mut [B::Tab]) {
        unsafe { B::tabs(cs, out) }
    }
    #[inline(always)]
    unsafe fn update(col: &mut [u8], t: B::Tab, f: &[u8]) {
        unsafe { B::madd(col, t, f) }
    }
    #[inline(always)]
    unsafe fn and_or(a: &[u8], m: &[u8]) -> u8 {
        unsafe { B::and_or(a, m) }
    }
    #[inline(always)]
    unsafe fn scale(dst: &mut [u8], c: u8, src: &[u8]) {
        unsafe { B::mul(dst, B::tab(c), src) }
    }
    #[inline(always)]
    fn inv(a: u8) -> u8 {
        inv_ct(a)
    }
    #[inline(always)]
    fn pivot_fix(p: u8) -> u8 {
        p ^ 1
    }
}

// ---------------------------------------------------------------- SWAR one-hot helpers
const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const HI1: u64 = 0x8080_8080_8080_8080;
const ONES: u64 = 0x0101_0101_0101_0101;

#[inline(always)]
fn ld64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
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

/// 0xFF in every byte whose 0x80 bit is set (`b` holds only 0x80 bits).
#[inline(always)]
fn widen80(b: u64) -> u64 {
    (b >> 7).wrapping_mul(0xFF)
}

/// One-hot pick of the first row whose label is free (0xFF) and whose entry in `col` is
/// nonzero; that row gets label `c`. Writes the 0x00/0xFF mask into `pick`, returns 0xFF iff
/// a row was found. Branch-free (the scan carries `found` as a mask).
#[inline(always)]
pub fn pick_first(col: &[u8], label: &mut [u8], pick: &mut [u8], c: u8) -> u8 {
    let mp = col.len();
    debug_assert!(mp % 8 == 0 && label.len() >= mp && pick.len() >= mp);
    let cb = (c as u64).wrapping_mul(ONES);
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
    let cb = (c as u64).wrapping_mul(ONES);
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

// ---------------------------------------------------------------- column-major Gauss-Jordan
/// Scratch of [`solve_colmajor`] and [`nullspace_colmajor`].
pub struct GjScratch<T> {
    label: Vec<u8>,
    pick: Vec<u8>,
    fcol: Vec<u8>,
    prow: Vec<u8>,
    coef: Vec<u8>,
    tabs: Vec<T>,
    onehot: Vec<u8>,
}

impl<T: Copy> GjScratch<T> {
    pub fn new(mp: usize, cols: usize, zero: T) -> Self {
        GjScratch {
            label: vec![0xFF; mp],
            pick: vec![0; mp],
            fcol: vec![0; mp],
            prow: vec![0; cols],
            coef: vec![0; cols],
            tabs: vec![zero; cols],
            onehot: Vec::new(),
        }
    }
}

/// Round `m` up to a multiple of 32 (column stride of the column-major layout).
pub const fn pad32(m: usize) -> usize {
    m.div_ceil(32) * 32
}

/// Constant-time solve of the overdetermined system `A x = b`, `A` m x k, stored column-major:
/// column `j` (`j < k`) at `a[j*mp..j*mp+m]`, `b` at `a[k*mp..]`, rows `m..mp` zero. Writes
/// `x` and returns 0xFF iff `A` has full column rank and the system is consistent (the result
/// of `decaps_core::ct_solve_unique`).
///
/// No rows move. For each column `c`: the pivot is the first unused row with a nonzero entry,
/// as a one-hot mask (`pick_first`); its value `p` and the pivot-row entries `p_j` of the later
/// columns are masked reductions; then each later column gets
/// `col_j -= (p_j / p) * f` with `f = col_c`, except `f = p - 1` at the pivot row, which
/// eliminates column `c` from every other row and normalizes the pivot row in one update.
/// That is one prepared multiplier per (pivot, column) applied to a whole column of `m` rows,
/// instead of one per (pivot, row) applied to a short row: the row-major schedule builds
/// `m` tables per pivot for rows of `k + 1 - c` bytes, this one builds `k - c` tables for
/// columns of `m` bytes.
#[inline(always)]
pub unsafe fn solve_colmajor<F: ColField>(
    a: &mut [u8],
    mp: usize,
    m: usize,
    k: usize,
    x: &mut [u8],
    s: &mut GjScratch<F::Tab>,
) -> u8 {
    assert!(k < 255 && m <= mp && mp % 32 == 0 && a.len() >= (k + 1) * mp && x.len() >= k);
    let label = &mut s.label[..mp];
    let pick = &mut s.pick[..mp];
    let fcol = &mut s.fcol[..mp];
    label.fill(0xFF);
    let mut full = 0xFFu8;
    for c in 0..k {
        let (done, rest) = a.split_at_mut((c + 1) * mp);
        let colc = &done[c * mp..];
        full &= pick_first(colc, label, pick, c as u8);
        let p = unsafe { F::and_or(colc, pick) };
        let inv = F::inv(p);
        let fix = F::pivot_fix(p);
        for i in 0..mp {
            fcol[i] = colc[i] ^ (pick[i] & (colc[i] ^ fix));
        }
        let nj = k - c; // columns c+1 ..= k (the last one is b)
        let rest = &mut rest[..nj * mp];
        for jj in 0..nj {
            s.prow[jj] = unsafe { F::and_or(&rest[jj * mp..(jj + 1) * mp], pick) };
        }
        unsafe {
            F::scale(&mut s.coef[..nj], inv, &s.prow[..nj]);
            F::tabs(&s.coef[..nj], &mut s.tabs[..nj]);
        }
        // Index loop: `chunks_exact_mut(mp)` divides by `mp` (a public stride, but DIV is not on
        // Intel's DOIT list, so the audit's rule G rejects it).
        for jj in 0..nj {
            unsafe { F::update(&mut rest[jj * mp..(jj + 1) * mp], s.tabs[jj], fcol) };
        }
    }
    let rhs = &a[k * mp..(k + 1) * mp];
    let consistent = free_rows_zero(label, rhs);
    for c in 0..k {
        x[c] = select_label(label, rhs, c as u8);
    }
    full & consistent
}

/// Constant-time right nullspace of the o x o matrix `y` (column-major, stride `op`), as in
/// `decaps_core::ct_right_nullspace`: writes the first `t` RREF basis vectors (or zeros) into
/// `out` (`t * o`) and returns 0xFF iff the nullity is at least 1. `y` is overwritten.
#[inline(always)]
pub unsafe fn nullspace_colmajor<B: GfOps>(
    y: &mut [u8],
    op: usize,
    o: usize,
    t: usize,
    out: &mut [u8],
    s: &mut GjScratch<B::Tab>,
) -> u8 {
    assert!(o < 255 && op % 32 == 0 && y.len() >= o * op);
    s.onehot.resize(o * op, 0);
    let label = &mut s.label[..op];
    let pick = &mut s.pick[..op];
    let fcol = &mut s.fcol[..op];
    label.fill(0xFF);
    let mut is_piv = vec![0u8; o];
    for c in 0..o {
        let found = pick_first(&y[c * op..(c + 1) * op], label, pick, c as u8);
        is_piv[c] = found;
        s.onehot[c * op..(c + 1) * op].copy_from_slice(pick);
        let colc = &y[c * op..(c + 1) * op];
        let p = unsafe { B::and_or(colc, pick) };
        let inv = inv_ct(p);
        let fix = p ^ 1;
        for i in 0..op {
            fcol[i] = colc[i] ^ (pick[i] & (colc[i] ^ fix));
        }
        // every column, the pivot column included (it becomes the unit vector)
        for j in 0..o {
            s.prow[j] = unsafe { B::and_or(&y[j * op..(j + 1) * op], pick) };
        }
        unsafe {
            B::mul(&mut s.coef[..o], B::tab(inv), &s.prow[..o]);
            B::tabs(&s.coef[..o], &mut s.tabs[..o]);
        }
        for j in 0..o {
            unsafe { B::madd(&mut y[j * op..(j + 1) * op], s.tabs[j], fcol) };
        }
    }
    // free column fc: v[fc] = 1, v[pc] = a[pivot row of pc][fc] (char 2: no sign)
    out[..t * o].fill(0);
    let mut filled = vec![0u8; t];
    let mut cur = vec![0u8; o];
    for fc in 0..o {
        let free = !is_piv[fc];
        let col = &y[fc * op..(fc + 1) * op];
        for pc in 0..o {
            let val = unsafe { B::and_or(col, &s.onehot[pc * op..(pc + 1) * op]) };
            cur[pc] = val & is_piv[pc];
        }
        cur[fc] = 1 & free;
        let mut placed = 0u8;
        for slot in 0..t {
            let take = free & !placed & !filled[slot];
            for (d, &v) in out[slot * o..(slot + 1) * o].iter_mut().zip(&cur) {
                *d = (v & take) | (*d & !take);
            }
            filled[slot] |= take;
            placed |= take;
        }
    }
    if t > 0 { filled[0] } else { 0 }
}

// ---------------------------------------------------------------- references (tests only)
/// Straightforward GF(2^8) Gauss-Jordan with branches and row swaps (row-major m x k, `b`):
/// returns `Some(x)` iff full column rank and consistent.
pub fn ref_solve(a: &[u8], b: &[u8], m: usize, k: usize) -> Option<Vec<u8>> {
    let w = k + 1;
    let mut g = vec![0u8; m * w];
    for i in 0..m {
        g[i * w..i * w + k].copy_from_slice(&a[i * k..(i + 1) * k]);
        g[i * w + k] = b[i];
    }
    for c in 0..k {
        let row = c; // the solve stops at the first column without a pivot
        let p = (row..m).find(|&i| g[i * w + c] != 0)?;
        for j in 0..w {
            g.swap(row * w + j, p * w + j);
        }
        let inv = inv_ct(g[row * w + c]);
        for j in 0..w {
            g[row * w + j] = mul_ct(g[row * w + j], inv);
        }
        for i in 0..m {
            if i != row && g[i * w + c] != 0 {
                let f = g[i * w + c];
                for j in 0..w {
                    g[i * w + j] ^= mul_ct(f, g[row * w + j]);
                }
            }
        }
    }
    if (k..m).any(|i| g[i * w + k] != 0) {
        return None;
    }
    Some((0..k).map(|i| g[i * w + k]).collect())
}

/// Reference right nullspace basis (RREF, free columns in order) of an o x o row-major matrix.
pub fn ref_nullspace(a: &[u8], o: usize) -> Vec<Vec<u8>> {
    let mut g = a.to_vec();
    let mut piv_cols = Vec::new();
    let mut row = 0;
    for c in 0..o {
        let Some(p) = (row..o).find(|&i| g[i * o + c] != 0) else { continue };
        for j in 0..o {
            g.swap(row * o + j, p * o + j);
        }
        let inv = inv_ct(g[row * o + c]);
        for j in 0..o {
            g[row * o + j] = mul_ct(g[row * o + j], inv);
        }
        for i in 0..o {
            if i != row && g[i * o + c] != 0 {
                let f = g[i * o + c];
                for j in 0..o {
                    g[i * o + j] ^= mul_ct(f, g[row * o + j]);
                }
            }
        }
        piv_cols.push(c);
        row += 1;
    }
    let mut basis = Vec::new();
    for fc in 0..o {
        if piv_cols.contains(&fc) {
            continue;
        }
        let mut v = vec![0u8; o];
        v[fc] = 1;
        for (r, &pc) in piv_cols.iter().enumerate() {
            v[pc] = g[r * o + fc];
        }
        basis.push(v);
    }
    basis
}

// ---------------------------------------------------------------- byte-matrix transpose
/// `dst` (cols x rows, row stride `ds`) = transpose of `src` (rows x cols, row stride `ss`).
/// 8 x 8 tiles with a 3-round SWAR transpose of eight `u64`, scalar edges. Public data only.
pub fn transpose(src: &[u8], rows: usize, cols: usize, ss: usize, dst: &mut [u8], ds: usize) {
    let (r8, c8) = (rows & !7, cols & !7);
    for r0 in (0..r8).step_by(8) {
        for c0 in (0..c8).step_by(8) {
            let mut w = [0u64; 8];
            for (i, wi) in w.iter_mut().enumerate() {
                *wi = ld64(src, (r0 + i) * ss + c0);
            }
            transpose8(&mut w);
            for (i, &wi) in w.iter().enumerate() {
                st64(dst, (c0 + i) * ds + r0, wi);
            }
        }
    }
    for r in 0..rows {
        let cs = if r < r8 { c8 } else { 0 };
        for c in cs..cols {
            dst[c * ds + r] = src[r * ss + c];
        }
    }
}

/// Transpose with a 16 x 16 tile kernel `tile16(src, ss, dst, ds)` over the full tiles and
/// [`transpose`] (8 x 8 SWAR tiles, scalar edges) over the two remaining strips.
#[inline(always)]
pub unsafe fn transpose_tiled(
    src: &[u8],
    rows: usize,
    cols: usize,
    ss: usize,
    dst: &mut [u8],
    ds: usize,
    tile16: impl Fn(*const u8, usize, *mut u8, usize),
) {
    if rows == 0 || cols == 0 {
        return;
    }
    assert!((rows - 1) * ss + cols <= src.len() && (cols - 1) * ds + rows <= dst.len());
    let (r16, c16) = (rows & !15, cols & !15);
    for r0 in (0..r16).step_by(16) {
        for c0 in (0..c16).step_by(16) {
            // in bounds: rows r0..r0+16 <= rows, columns c0..c0+16 <= cols (asserted above)
            tile16(unsafe { src.as_ptr().add(r0 * ss + c0) }, ss, unsafe { dst.as_mut_ptr().add(c0 * ds + r0) }, ds);
        }
    }
    if r16 < rows {
        transpose(&src[r16 * ss..], rows - r16, cols, ss, &mut dst[r16..], ds);
    }
    if c16 < cols && r16 > 0 {
        transpose(&src[c16..], r16, cols - c16, ss, &mut dst[c16 * ds..], ds);
    }
}

/// Transpose an 8 x 8 byte matrix held as eight little-endian rows.
#[inline(always)]
fn transpose8(w: &mut [u64; 8]) {
    // swap 4x4 blocks, then 2x2, then single bytes
    for i in 0..4 {
        let t = ((w[i] >> 32) ^ w[i + 4]) & 0x0000_0000_FFFF_FFFF;
        w[i] ^= t << 32;
        w[i + 4] ^= t;
    }
    for i in [0usize, 1, 4, 5] {
        let t = ((w[i] >> 16) ^ w[i + 2]) & 0x0000_FFFF_0000_FFFF;
        w[i] ^= t << 16;
        w[i + 2] ^= t;
    }
    for i in [0usize, 2, 4, 6] {
        let t = ((w[i] >> 8) ^ w[i + 1]) & 0x00FF_00FF_00FF_00FF;
        w[i] ^= t << 8;
        w[i + 1] ^= t;
    }
}

/// Self-test of one backend's slice kernels and solvers (inlined into the caller, which carries
/// the backend's target features).
#[inline(always)]
pub fn self_test_backend<B: GfOps>(rng: &mut crate::Rng) {
    // tables and slice kernels: every product, odd lengths and every tail
    let all: Vec<u8> = (0..=255).collect();
    for c in 0..=255u8 {
        let expect: Vec<u8> = all.iter().map(|&s| crate::gf_mul_ref(c, s)).collect();
        let mut d = vec![0u8; 256];
        unsafe { B::madd(&mut d, B::tab(c), &all) };
        assert_eq!(d, expect, "{} madd c = {c}", B::NAME);
        let mut d = vec![0x5Au8; 256];
        unsafe { B::mul(&mut d, B::tab(c), &all) };
        assert_eq!(d, expect, "{} mul c = {c}", B::NAME);
    }
    let cs: Vec<u8> = (0..=255).collect();
    let mut tb = vec![unsafe { B::tab(0) }; 256];
    unsafe { B::tabs(&cs, &mut tb) };
    for (c, &t) in tb.iter().enumerate() {
        let mut d = vec![0u8; 256];
        unsafe { B::madd(&mut d, t, &all) };
        assert!(d.iter().zip(&all).all(|(&x, &s)| x == crate::gf_mul_ref(c as u8, s)), "{} tabs c = {c}", B::NAME);
    }
    for len in (1..=80).chain([95, 96, 97, 104, 152, 156, 204, 228, 306, 468, 480, 918, 928]) {
        let src: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
        let d0: Vec<u8> = (0..len).map(|_| rng.byte()).collect();
        let c3 = [rng.byte(), rng.byte(), rng.byte()];
        let e = |c: u8| -> Vec<u8> { d0.iter().zip(&src).map(|(&d, &s)| d ^ crate::gf_mul_ref(c, s)).collect() };
        let mut d = d0.clone();
        unsafe { B::madd(&mut d, B::tab(c3[0]), &src) };
        assert_eq!(d, e(c3[0]), "{} madd len {len}", B::NAME);
        let (mut a0, mut a1, mut a2) = (d0.clone(), d0.clone(), d0.clone());
        unsafe { B::madd3(&mut a0, &mut a1, &mut a2, [B::tab(c3[0]), B::tab(c3[1]), B::tab(c3[2])], &src) };
        assert_eq!((a0, a1, a2), (e(c3[0]), e(c3[1]), e(c3[2])), "{} madd3 len {len}", B::NAME);
        let mut d = vec![0xA5u8; len];
        unsafe { B::mul(&mut d, B::tab(c3[1]), &src) };
        assert!(d.iter().zip(&src).all(|(&x, &s)| x == crate::gf_mul_ref(c3[1], s)), "{} mul len {len}", B::NAME);
        let (b0, b1, b2): (Vec<u8>, Vec<u8>, Vec<u8>) =
            ((0..len).map(|_| rng.byte()).collect(), (0..len).map(|_| rng.byte()).collect(), (0..len).map(|_| rng.byte()).collect());
        if B::NATIVE_VV {
            let dref = |b: &[u8]| src.iter().zip(b).fold(0u8, |s, (&x, &y)| s ^ crate::gf_mul_ref(x, y));
            assert_eq!(unsafe { B::dot3(&src, &b0, &b1, &b2) }, [dref(&b0), dref(&b1), dref(&b2)], "{} dot3 len {len}", B::NAME);
        }
        if len % 32 == 0 {
            let m: Vec<u8> = (0..len).map(|i| if i == len / 3 { 0xFF } else { 0 }).collect();
            assert_eq!(unsafe { B::and_or(&src, &m) }, src[len / 3], "{} and_or len {len}", B::NAME);
        }
    }
    // transposes (full tiles, strips, padded strides)
    for (r, c, pad) in [(1usize, 1usize, 0usize), (8, 8, 0), (13, 21, 3), (16, 16, 0), (17, 33, 0), (40, 156, 0), (156, 40, 0), (104, 104, 0), (52, 104, 12), (104, 52, 0), (156, 156, 0), (204, 102, 0), (52, 52, 12), (306, 82, 0)] {
        let (ss, ds) = (c + pad, r + pad);
        let src: Vec<u8> = (0..r * ss).map(|_| rng.byte()).collect();
        let mut dst = vec![0xEEu8; c * ds];
        unsafe { B::transpose(&src, r, c, ss, &mut dst, ds) };
        for i in 0..r {
            for j in 0..c {
                assert_eq!(dst[j * ds + i], src[i * ss + j], "{} transpose {r}x{c}", B::NAME);
            }
        }
        for j in 0..c {
            assert!(dst[j * ds + r..(j + 1) * ds].iter().all(|&x| x == 0xEE), "{} transpose {r}x{c} wrote padding", B::NAME);
        }
    }
    // batched multiplier preparation with a remainder
    let cs: Vec<u8> = (0..37).map(|_| rng.byte()).collect();
    let mut tb = vec![unsafe { B::tab(0) }; 37];
    unsafe { B::tabs(&cs, &mut tb) };
    for (j, &t) in tb.iter().enumerate() {
        let mut d = vec![0u8; 256];
        unsafe { B::madd(&mut d, t, &all) };
        assert!(d.iter().zip(&all).all(|(&x, &s)| x == crate::gf_mul_ref(cs[j], s)), "{} tabs remainder {j}", B::NAME);
    }
    // solver against the reference: random, rank-deficient, inconsistent and zero-column systems
    for (m, k) in [(9usize, 3usize), (30, 10), (60, 20), (100, 33), (156, 50), (468, 101)] {
        let mp = pad32(m);
        for trial in 0..8 {
            let mut a: Vec<u8> = (0..m * k).map(|_| rng.byte()).collect();
            let x0: Vec<u8> = (0..k).map(|_| rng.byte()).collect();
            match trial {
                1 => {
                    // column k-1 = column 0 + column 1 (rank deficient)
                    for i in 0..m {
                        a[i * k + k - 1] = a[i * k] ^ a[i * k + 1];
                    }
                }
                2 => {
                    for i in 0..m {
                        a[i * k + k / 2] = 0;
                    }
                }
                3 => {
                    // sparse: many zero pivots on the way
                    for v in a.iter_mut() {
                        if rng.byte() < 200 {
                            *v = 0;
                        }
                    }
                }
                _ => {}
            }
            let mut b: Vec<u8> = (0..m).map(|i| (0..k).fold(0u8, |s, j| s ^ crate::gf_mul_ref(a[i * k + j], x0[j]))).collect();
            if trial == 4 {
                b[m - 1] ^= 1; // inconsistent (m > k)
            }
            let mut cm = vec![0u8; (k + 1) * mp];
            for i in 0..m {
                for j in 0..k {
                    cm[j * mp + i] = a[i * k + j];
                }
                cm[k * mp + i] = b[i];
            }
            let mut x = vec![0u8; k];
            let mut s = GjScratch::new(mp, k + 1, unsafe { B::tab(0) });
            let ok = unsafe { solve_colmajor::<Gf<B>>(&mut cm, mp, m, k, &mut x, &mut s) };
            let r = ref_solve(&a, &b, m, k);
            assert_eq!(ok == 0xFF, r.is_some(), "{} solve ok m {m} k {k} trial {trial}", B::NAME);
            assert!(ok == 0 || ok == 0xFF);
            if let Some(xr) = r {
                assert_eq!(x, xr, "{} solve x m {m} k {k} trial {trial}", B::NAME);
            }
        }
    }
    // nullspace against the reference (rank o - r for several r)
    for (o, r) in [(10usize, 4usize), (20, 17), (33, 33), (52, 40), (52, 0)] {
        let op = pad32(o);
        let u: Vec<u8> = (0..o * r).map(|_| rng.byte()).collect();
        let v: Vec<u8> = (0..o * r).map(|_| rng.byte()).collect();
        let y: Vec<u8> = (0..o * o)
            .map(|ij| (0..r).fold(0u8, |s, l| s ^ crate::gf_mul_ref(u[(ij / o) * r + l], v[(ij % o) * r + l])))
            .collect();
        let mut cm = vec![0u8; o * op];
        for i in 0..o {
            for j in 0..o {
                cm[j * op + i] = y[i * o + j];
            }
        }
        let t = 3;
        let mut out = vec![0u8; t * o];
        let mut s = GjScratch::new(op, o, unsafe { B::tab(0) });
        let has = unsafe { nullspace_colmajor::<B>(&mut cm, op, o, t, &mut out, &mut s) };
        let basis = ref_nullspace(&y, o);
        assert_eq!(has == 0xFF, !basis.is_empty(), "{} nullspace has o {o} r {r}", B::NAME);
        for slot in 0..t {
            let want = basis.get(slot).cloned().unwrap_or(vec![0u8; o]);
            assert_eq!(&out[slot * o..(slot + 1) * o], &want[..], "{} nullspace o {o} r {r} slot {slot}", B::NAME);
        }
    }
}

/// Portable checks (transpose, inverse) run once.
pub fn self_test_portable(rng: &mut crate::Rng) {
    for a in 1..=255u8 {
        assert_eq!(crate::gf_mul_ref(a, inv_ct(a)), 1, "inv {a}");
    }
    assert_eq!(inv_ct(0), 0);
    self_test_backend::<Portable>(rng);
}
