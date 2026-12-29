//! End-to-end skeleton benchmark (`cargo run --release -- e2e`): BiVine encapsulation and
//! decapsulation, single thread, with the operations of `kem.rs` / `decaps_core.rs` in the same
//! order, over F_251 (three variants) and over GF(2^8) (one per kernel backend).
//!
//! - F_251, as today: the crate's own pieces (`xof`, `domain`, `simd`, `decaps_core`) wired as in
//!   `kem::encaps_deterministic` and `decaps_core::decaps_core`; calibrated against the real
//!   `kem::encaps_deterministic` / `kem::decaps` (built without `parallel`) and checked bit for
//!   bit against them.
//! - F_251 + vectorized public rejection sampler (the fair baseline): `squeeze_fp_public(_4)`
//!   with a NEON/PSHUFB left-pack compaction instead of the byte loop, bit-exact.
//! - F_251 + vectorized sampler + column-major Gauss-Jordan (`gf::solve_colmajor` with the
//!   crate's `ct_row_elim`): the field-independent restructuring applied to F_251 as well.
//! - GF(2^8): public matrices, secrets and noise are bytes used directly (no rejection, no
//!   reduction); products through a `gf::GfOps` backend. Where F_251 uses a dot product the
//!   backends with a cheap variable x variable product (PMULL, GFNI) use one; the others (PSHUFB)
//!   use scalar x vector updates over transposed operands (see `gf_decaps`).
//!
//! Not modelled (both fields alike): scratch zeroization, the fault-hook plumbing of
//! `fo_decide` (replaced by the plain mask logic), and `Matrix` wrappers.

#![allow(clippy::needless_range_loop)]

use std::time::Instant;

use bivine_kem::ct::opaque;
use bivine_kem::decaps_core;
use bivine_kem::domain;
use bivine_kem::field::Fp;
use bivine_kem::kem;
use bivine_kem::params::Params;
use bivine_kem::simd::{axpy_u32, ct_row_elim, dot_fp};
use bivine_kem::xof::{Shake128, Shake128x4};

use crate::gf::{self, ColField, Gf, GfOps, GjScratch, nullspace_colmajor, pad32, solve_colmajor};

pub const LEVELS: [Params; 3] = [Params::BIVINE_128, Params::BIVINE_192, Params::BIVINE_256];
const T: usize = 3;

// ---------------------------------------------------------------- phase profile
/// Phase marks (`E2E_PROFILE`): each `mark(name)` ends the phase `name`; repeated names add up.
/// About 20 ns per mark, and nothing when profiling is off.
pub mod prof {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    pub static ON: AtomicBool = AtomicBool::new(false);
    thread_local! {
        static MARKS: RefCell<Vec<(&'static str, Instant)>> = const { RefCell::new(Vec::new()) };
    }

    #[inline(always)]
    pub fn mark(name: &'static str) {
        if ON.load(Ordering::Relaxed) {
            MARKS.with(|m| m.borrow_mut().push((name, Instant::now())));
        }
    }

    /// Phase times (ms) of the last call, summed by name, in order of first appearance.
    pub fn take() -> Vec<(&'static str, f64)> {
        MARKS.with(|m| {
            let mut m = m.borrow_mut();
            let mut out: Vec<(&'static str, f64)> = Vec::new();
            for w in m.windows(2) {
                let dt = (w[1].1 - w[0].1).as_secs_f64() * 1e3;
                match out.iter_mut().find(|e| e.0 == w[1].0) {
                    Some(e) => e.1 += dt,
                    None => out.push((w[1].0, dt)),
                }
            }
            m.clear();
            out
        })
    }
}

// ---------------------------------------------------------------- byte <-> Fp views
/// `Fp` is `#[repr(transparent)]` over `u8`; callers only view canonical bytes (`< 251`).
#[inline(always)]
pub fn as_fp(b: &[u8]) -> &[Fp] {
    // SAFETY: same size, alignment and layout.
    unsafe { core::slice::from_raw_parts(b.as_ptr() as *const Fp, b.len()) }
}

#[inline(always)]
pub fn as_fp_mut(b: &mut [u8]) -> &mut [Fp] {
    // SAFETY: as `as_fp`; every write stores a canonical `Fp`.
    unsafe { core::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut Fp, b.len()) }
}

#[inline(always)]
fn zero_mask(x: u8) -> u8 {
    ((opaque(x) as u16).wrapping_sub(1) >> 8) as u8
}

// ---------------------------------------------------------------- vectorized F_251 sampler
/// Public rejection sampler: bit-exact to `Shake128::squeeze_fp_public` and
/// `Shake128x4::squeeze_fp_public_4` (same chunk sizes, same squeeze calls), with the
/// accept-and-compact step done 16 bytes at a time by a left-pack shuffle (`tbl`/`pshufb`)
/// indexed by the accept mask. The mask is public (the expanded matrices are public).
pub mod fsamp {
    use bivine_kem::xof::{Shake128, Shake128x4};

    const fn pack_table() -> [[u8; 8]; 256] {
        let mut t = [[0x80u8; 8]; 256];
        let mut m = 0;
        while m < 256 {
            let mut j = 0;
            let mut b = 0;
            while b < 8 {
                if (m >> b) & 1 == 1 {
                    t[m][j] = b as u8;
                    j += 1;
                }
                b += 1;
            }
            m += 1;
        }
        t
    }
    static PACK: [[u8; 8]; 256] = pack_table();
    /// Popcount of a byte (aarch64 has no scalar popcount without FEAT_CSSC; x86 then needs
    /// only SSSE3, not POPCNT).
    #[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
    static CNT: [u8; 256] = {
        let mut t = [0u8; 256];
        let mut i = 0;
        while i < 256 {
            t[i] = (i as u32).count_ones() as u8;
            i += 1;
        }
        t
    };

    #[inline(always)]
    fn req(target: usize, f: usize) -> usize {
        let need = target - f;
        core::cmp::min(256, need + (need >> 4) + 16)
    }

    /// Appends the accepted bytes of the 16 at `src` (only the first `valid`) at `dst`; writes
    /// up to 16 bytes; returns the number accepted.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn block16(src: *const u8, valid: usize, dst: *mut u8) -> usize {
        use core::arch::aarch64::*;
        const IDX: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        unsafe {
            let v = vld1q_u8(src);
            let ok = vandq_u8(vcltq_u8(v, vdupq_n_u8(251)), vcltq_u8(vld1q_u8(IDX.as_ptr()), vdupq_n_u8(valid as u8)));
            let bits = vandq_u8(ok, vld1q_u8(BITS.as_ptr()));
            let lo = vaddv_u8(vget_low_u8(bits)) as usize;
            let hi = vaddv_u8(vget_high_u8(bits)) as usize;
            vst1_u8(dst, vtbl1_u8(vget_low_u8(v), vld1_u8(PACK[lo].as_ptr())));
            let nl = CNT[lo] as usize;
            vst1_u8(dst.add(nl), vtbl1_u8(vget_high_u8(v), vld1_u8(PACK[hi].as_ptr())));
            nl + CNT[hi] as usize
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn block16(src: *const u8, valid: usize, dst: *mut u8) -> usize {
        use core::arch::x86_64::*;
        unsafe {
            let v = _mm_loadu_si128(src as *const __m128i);
            let ok = _mm_cmpeq_epi8(_mm_min_epu8(v, _mm_set1_epi8(250u8 as i8)), v);
            let m = (_mm_movemask_epi8(ok) as u32) & ((1u32 << valid) - 1);
            let (lo, hi) = ((m & 0xFF) as usize, (m >> 8) as usize);
            let pl = _mm_loadl_epi64(PACK[lo].as_ptr() as *const __m128i);
            _mm_storel_epi64(dst as *mut __m128i, _mm_shuffle_epi8(v, pl));
            let nl = CNT[lo] as usize;
            let ph = _mm_add_epi8(_mm_loadl_epi64(PACK[hi].as_ptr() as *const __m128i), _mm_set1_epi8(8));
            _mm_storel_epi64(dst.add(nl) as *mut __m128i, _mm_shuffle_epi8(v, ph));
            nl + CNT[hi] as usize
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[inline(always)]
    unsafe fn block16(src: *const u8, valid: usize, dst: *mut u8) -> usize {
        let mut j = 0;
        for i in 0..valid {
            unsafe {
                let b = *src.add(i);
                if b < 251 {
                    *dst.add(j) = b;
                    j += 1;
                }
            }
        }
        j
    }

    /// Append the bytes `< 251` of `chunk[..r]` to `out[f..]`; stop once `target` is reached
    /// (the rest of the chunk is discarded, as in the scalar loop). `chunk` is readable 16
    /// bytes past `r`; `out` has 16 bytes of slack past `target`.
    #[inline(always)]
    fn compact(chunk: &[u8], r: usize, out: &mut [u8], mut f: usize, target: usize) -> usize {
        assert!(out.len() >= target + 16 && chunk.len() >= r + 16);
        let mut i = 0;
        while i < r && f < target {
            let valid = (r - i).min(16);
            // SAFETY: i < r, so i + 16 <= chunk.len(); f < target, so f + 16 <= out.len().
            f += unsafe { block16(chunk.as_ptr().add(i), valid, out.as_mut_ptr().add(f)) };
            i += 16;
        }
        f.min(target)
    }

    /// Unconsumed output of one lane's SHAKE128 stream, `buf[head..end]`, with 16 readable
    /// bytes past `end`. Each lane's consumption depends only on its own bytes (the request
    /// sizes follow its own fill level), so lanes can be drained one after the other from
    /// streams squeezed four at a time, in large blocks: the bytes and the discards are those
    /// of `squeeze_fp_public_4`, without one `squeeze_4` call per 256-byte chunk.
    #[derive(Default)]
    struct Lane {
        buf: Vec<u8>,
        head: usize,
        end: usize,
    }

    impl Lane {
        fn avail(&self) -> usize {
            self.end - self.head
        }
        /// Drop the consumed prefix and make room for `amt` more bytes; returns the slice to fill.
        fn grow(&mut self, amt: usize) -> &mut [u8] {
            self.buf.copy_within(self.head..self.end, 0);
            self.end -= self.head;
            self.head = 0;
            if self.buf.len() < self.end + amt + 16 {
                // never shrinks: bytes past `end` are stale and only read as masked-off slack
                self.buf.resize(self.end + amt + 16, 0);
            }
            let s = self.end;
            self.end += amt;
            &mut self.buf[s..s + amt]
        }
    }

    /// Bytes to squeeze when a lane is short: at least the chunk, else the expected remainder
    /// (acceptance 251/256) plus a margin.
    #[inline(always)]
    fn refill_amount(r: usize, avail: usize, need: usize) -> usize {
        (r - avail).max(need + need / 32 + 32)
    }

    /// Four-lane public sampler; keep one per `Shake128x4` (its streams carry over from one
    /// call to the next, e.g. L, P, Q).
    #[derive(Default)]
    pub struct Sampler4 {
        lanes: [Lane; 4],
    }

    impl Sampler4 {
        /// Forget the buffered stream (before switching to another XOF).
        pub fn reset(&mut self) {
            for l in &mut self.lanes {
                (l.head, l.end) = (0, 0);
            }
        }

        #[inline(always)]
        fn squeeze_impl(&mut self, x4: &mut Shake128x4, outs: [&mut [u8]; 4], target: usize) {
            for (l, out) in outs.into_iter().enumerate() {
                let mut f = 0;
                while f < target {
                    let r = req(target, f);
                    if self.lanes[l].avail() < r {
                        // all four streams advance together (one 4-way Keccak per block)
                        let amt = refill_amount(r, self.lanes[l].avail(), target - f);
                        let [a, b, c, d] = &mut self.lanes;
                        x4.squeeze_4([a.grow(amt), b.grow(amt), c.grow(amt), d.grow(amt)]);
                    }
                    let lane = &mut self.lanes[l];
                    f = compact(&lane.buf[lane.head..], r, out, f, target);
                    lane.head += r;
                }
            }
        }

        /// `x4.squeeze_fp_public_4` into `outs[l][..target]` (each with 16 bytes of slack).
        pub fn squeeze(&mut self, x4: &mut Shake128x4, outs: [&mut [u8]; 4], target: usize) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "ssse3")]
                fn f(s: &mut Sampler4, x4: &mut Shake128x4, outs: [&mut [u8]; 4], target: usize) {
                    s.squeeze_impl(x4, outs, target)
                }
                assert!(available());
                // SAFETY: features checked above.
                unsafe { f(self, x4, outs, target) }
            }
            #[cfg(not(target_arch = "x86_64"))]
            self.squeeze_impl(x4, outs, target)
        }
    }

    /// One-lane public sampler (`Shake128::squeeze_fp_public`).
    #[derive(Default)]
    pub struct Sampler1 {
        lane: Lane,
    }

    impl Sampler1 {
        pub fn reset(&mut self) {
            (self.lane.head, self.lane.end) = (0, 0);
        }

        #[inline(always)]
        fn squeeze_impl(&mut self, x: &mut Shake128, out: &mut [u8], target: usize) {
            let lane = &mut self.lane;
            let mut f = 0;
            while f < target {
                let r = req(target, f);
                if lane.avail() < r {
                    let amt = refill_amount(r, lane.avail(), target - f);
                    x.squeeze(lane.grow(amt));
                }
                f = compact(&lane.buf[lane.head..], r, out, f, target);
                lane.head += r;
            }
        }

        /// `x.squeeze_fp_public` into `out[..target]` (with 16 bytes of slack).
        pub fn squeeze(&mut self, x: &mut Shake128, out: &mut [u8], target: usize) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "ssse3")]
                fn f(s: &mut Sampler1, x: &mut Shake128, out: &mut [u8], target: usize) {
                    s.squeeze_impl(x, out, target)
                }
                assert!(available());
                // SAFETY: features checked above.
                unsafe { f(self, x, out, target) }
            }
            #[cfg(not(target_arch = "x86_64"))]
            self.squeeze_impl(x, out, target)
        }
    }

    /// Whether the vector sampler runs on this CPU.
    pub fn available() -> bool {
        #[cfg(target_arch = "x86_64")]
        return std::arch::is_x86_feature_detected!("ssse3");
        #[cfg(not(target_arch = "x86_64"))]
        true
    }
}

/// Bit-exactness of the vector sampler against the crate's scalar sampler.
pub fn self_test_sampler() {
    for (s, &target) in [1usize, 7, 15, 16, 17, 31, 100, 255, 256, 257, 2704, 5408, 10816, 20808].iter().enumerate() {
        let seed = [s as u8; 32];
        let ins = [0usize, 1, 2, 3].map(|l| domain::pub_input(1, &seed, l));
        let mut a = Shake128x4::new_absorbed_short([&ins[0], &ins[1], &ins[2], &ins[3]]);
        let mut b = Shake128x4::new_absorbed_short([&ins[0], &ins[1], &ins[2], &ins[3]]);
        let mut vs = fsamp::Sampler4::default();
        for round in 0..3 {
            let mut want: [Vec<Fp>; 4] = core::array::from_fn(|_| vec![Fp::ZERO; target]);
            {
                let [w0, w1, w2, w3] = &mut want;
                a.squeeze_fp_public_4([w0, w1, w2, w3]);
            }
            let mut got: [Vec<u8>; 4] = core::array::from_fn(|_| vec![0u8; target + 16]);
            {
                let [g0, g1, g2, g3] = &mut got;
                vs.squeeze(&mut b, [g0, g1, g2, g3], target);
            }
            for l in 0..4 {
                assert!(want[l].iter().zip(&got[l]).all(|(w, &g)| w.value() == g), "sampler x4 target {target} round {round} lane {l}");
            }
        }
        let mut x = domain::shake128(domain::PUB, 1);
        x.update(&seed);
        let mut y = domain::shake128(domain::PUB, 1);
        y.update(&seed);
        let mut vs1 = fsamp::Sampler1::default();
        for round in 0..3 {
            let mut want = vec![Fp::ZERO; target];
            x.squeeze_fp_public(&mut want);
            let mut got = vec![0u8; target + 16];
            vs1.squeeze(&mut y, &mut got, target);
            assert!(want.iter().zip(&got).all(|(w, &g)| w.value() == g), "sampler x1 target {target} round {round}");
        }
    }
}

// ---------------------------------------------------------------- F_251 column-major solver field
/// F_251 for `gf::solve_colmajor`: the column update is the crate's `ct_row_elim`.
pub struct F251Col;

impl ColField for F251Col {
    type Tab = Fp;
    #[inline(always)]
    unsafe fn tabs(cs: &[u8], out: &mut [Fp]) {
        for (o, &c) in out.iter_mut().zip(cs) {
            *o = Fp::new_checked(c);
        }
    }
    #[inline(always)]
    unsafe fn update(col: &mut [u8], t: Fp, f: &[u8]) {
        ct_row_elim(as_fp_mut(col), t, as_fp(f));
    }
    #[inline(always)]
    unsafe fn and_or(a: &[u8], m: &[u8]) -> u8 {
        let mut acc = 0u64;
        let (a8, m8) = (a.as_chunks::<8>().0, m.as_chunks::<8>().0);
        for (x, y) in a8.iter().zip(m8) {
            acc |= u64::from_le_bytes(*x) & u64::from_le_bytes(*y);
        }
        acc |= acc >> 32;
        acc |= acc >> 16;
        acc |= acc >> 8;
        acc as u8
    }
    #[inline(always)]
    unsafe fn scale(dst: &mut [u8], c: u8, src: &[u8]) {
        let c = Fp::new_checked(c);
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = (c * Fp::new_checked(s)).value();
        }
    }
    #[inline(always)]
    fn inv(a: u8) -> u8 {
        Fp::new_checked(a).inv().value()
    }
    #[inline(always)]
    fn pivot_fix(p: u8) -> u8 {
        (Fp::new_checked(p) - Fp::ONE).value()
    }
}

/// F_251 column-major solve (`a` column-major, stride `mp`, `b` in column `k`).
pub fn f251_solve_colmajor(a: &mut [u8], mp: usize, m: usize, k: usize, x: &mut [u8]) -> u8 {
    let mut s = GjScratch::new(mp, k + 1, Fp::ZERO);
    // SAFETY: no target features involved.
    unsafe { solve_colmajor::<F251Col>(a, mp, m, k, x, &mut s) }
}

// ---------------------------------------------------------------- F_251 skeleton
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Sampler {
    Scalar,
    Vector,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Solver {
    Crate,
    ColMajor,
}

/// Secret key material of the F_251 skeleton (copied out of a real `SecretKey`).
pub struct F251Sk {
    pub params: Params,
    pub s_l: Vec<Fp>,
    pub s_r: Vec<Fp>,
    pub s_rej: [u8; 96],
    pub pk_hash: [u8; 32],
    pub pk_seed: [u8; 32],
    pub r_blocks: Vec<Fp>,
}

impl F251Sk {
    pub fn new(params: Params, seed: &[u8; 96], sk: &kem::SecretKey) -> Self {
        // s_rej is crate-private: re-derive it exactly as keygen_deterministic does
        let pk_seed = domain::shake256_32(domain::PKSEED, params.id, &[&seed[..32]]);
        let mut xof = domain::shake256(domain::KEYGEN, params.id);
        xof.update(&pk_seed);
        xof.update(&seed[32..]);
        let s_rej = xof.squeeze_96();
        assert_eq!(&pk_seed, sk.public_key().pk_seed());
        F251Sk {
            params,
            s_l: sk.s_l().data().to_vec(),
            s_r: sk.s_r().data().to_vec(),
            s_rej,
            pk_hash: *sk.pk_hash(),
            pk_seed,
            r_blocks: sk.public_key().r_blocks().to_vec(),
        }
    }
}

const fn lpq_len(p: Params) -> usize {
    let v = p.n - p.o;
    v * v + 2 * v * p.o
}

/// Block buffers of four forms (L, P, Q contiguous per lane, +16 slack) and the vector
/// sampler state, reused across forms.
struct Expander {
    bufs: [Vec<u8>; 4],
    s4: fsamp::Sampler4,
    s1: fsamp::Sampler1,
}

impl Expander {
    fn new(params: Params) -> Self {
        Expander {
            bufs: core::array::from_fn(|_| vec![0u8; lpq_len(params) + 16]),
            s4: Default::default(),
            s1: Default::default(),
        }
    }
}

/// `expand_public_blocks_x4`: blocks L, P, Q of four forms.
fn f251_expand4(params: Params, pk_seed: &[u8; 32], idx: usize, ex: &mut Expander, s: Sampler) {
    let (v, o) = (params.n - params.o, params.o);
    let ins = [0usize, 1, 2, 3].map(|l| domain::pub_input(params.id, pk_seed, idx + l));
    let mut x4 = Shake128x4::new_absorbed_short([&ins[0], &ins[1], &ins[2], &ins[3]]);
    let [b0, b1, b2, b3] = &mut ex.bufs;
    let vs = &mut ex.s4;
    vs.reset();
    for (off, len) in [(0, v * v), (v * v, v * o), (v * v + v * o, o * v)] {
        match s {
            Sampler::Scalar => x4.squeeze_fp_public_4([
                as_fp_mut(&mut b0[off..off + len]),
                as_fp_mut(&mut b1[off..off + len]),
                as_fp_mut(&mut b2[off..off + len]),
                as_fp_mut(&mut b3[off..off + len]),
            ]),
            Sampler::Vector => vs.squeeze(&mut x4, [&mut b0[off..], &mut b1[off..], &mut b2[off..], &mut b3[off..]], len),
        }
    }
}

/// `expand_public_blocks` (one lane), used for the `K mod 4` tail.
fn f251_expand1(params: Params, pk_seed: &[u8; 32], idx: usize, ex: &mut Expander, s: Sampler) {
    let (v, o) = (params.n - params.o, params.o);
    let mut x = domain::shake128(domain::PUB, params.id);
    x.update(pk_seed);
    x.update(&(idx as u32).to_le_bytes());
    let buf = &mut ex.bufs[0];
    let vs = &mut ex.s1;
    vs.reset();
    for (off, len) in [(0, v * v), (v * v, v * o), (v * v + v * o, o * v)] {
        match s {
            Sampler::Scalar => x.squeeze_fp_public(as_fp_mut(&mut buf[off..off + len])),
            Sampler::Vector => vs.squeeze(&mut x, &mut buf[off..], len),
        }
    }
}

/// Expand forms `idx..` (four if `idx + 3 < k`, else one); returns the number expanded.
fn f251_expand(params: Params, pk_seed: &[u8; 32], idx: usize, ex: &mut Expander, s: Sampler) -> usize {
    if idx + 3 < params.k {
        f251_expand4(params, pk_seed, idx, ex, s);
        4
    } else {
        f251_expand1(params, pk_seed, idx, ex, s);
        1
    }
}

fn f251_blocks(params: Params, buf: &[u8]) -> (&[Fp], &[Fp], &[Fp]) {
    let (v, o) = (params.n - params.o, params.o);
    let b = as_fp(&buf[..lpq_len(params)]);
    let (l, rest) = b.split_at(v * v);
    let (p, q) = rest.split_at(v * o);
    (l, p, q)
}

/// `kem::encaps_deterministic`, single thread.
pub fn f251_encaps(pk: &kem::PublicKey, seed: &[u8; 96], s: Sampler) -> (Vec<u8>, [u8; 32]) {
    prof::mark("start");
    let params = pk.params();
    let (n, v, o, k, re) = (params.n, params.n - params.o, params.o, params.k, params.r_e);
    let pk_hash = pk.hash();
    prof::mark("pk hash");
    let mut xr = domain::shake256(domain::R, params.id);
    xr.update(&pk_hash);
    xr.update(seed);
    let mut r = vec![Fp::ZERO; k];
    xr.squeeze_fp_secret_ct(&mut r);
    let r_bytes: Vec<u8> = r.iter().map(|x| x.value()).collect();
    let mut xe = domain::shake256(domain::E, params.id);
    xe.update(&pk_hash);
    xe.update(&r_bytes);
    let mut u = vec![Fp::ZERO; n * re];
    xe.squeeze_fp_secret_ct(&mut u);
    let mut vv = vec![Fp::ZERO; n * re];
    xe.squeeze_fp_secret_ct(&mut vv);
    prof::mark("r, U, V (SHAKE256)");
    // E = U V^T (Matrix::mul_rhs_transpose)
    let mut e = vec![Fp::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            e[i * n + j] = dot_fp(&u[i * re..(i + 1) * re], &vv[j * re..(j + 1) * re]);
        }
    }
    prof::mark("E = U V^T");
    // sum_i r_i M_i (compute_linear_combination)
    let mut acc = vec![0u32; n * n];
    let mut ex = Expander::new(params);
    let mut idx = 0;
    while idx < k {
        let lanes = f251_expand(params, pk.pk_seed(), idx, &mut ex, s);
        prof::mark("expand M_i (SHAKE128 x4)");
        for lane in 0..lanes {
            let (l, p, q) = f251_blocks(params, &ex.bufs[lane]);
            let rb = pk.r_block_slice(idx + lane);
            let ri = r[idx + lane].value();
            for row in 0..v {
                let dst = &mut acc[row * n..(row + 1) * n];
                axpy_u32(&mut dst[..v], ri, &l[row * v..(row + 1) * v]);
                axpy_u32(&mut dst[v..], ri, &p[row * o..(row + 1) * o]);
            }
            for row in 0..o {
                let dst = &mut acc[(v + row) * n..(v + row + 1) * n];
                axpy_u32(&mut dst[..v], ri, &q[row * v..(row + 1) * v]);
                axpy_u32(&mut dst[v..], ri, &rb[row * o..(row + 1) * o]);
            }
        }
        prof::mark("sum r_i M_i");
        idx += lanes;
    }
    let c: Vec<u8> = acc.iter().zip(&e).map(|(&a, &ei)| (Fp::from_u32(a) + ei).value()).collect();
    let ss = domain::shake256_32(domain::SS, params.id, &[&pk_hash, &r_bytes, &c]);
    prof::mark("C, shared secret");
    (c, ss)
}

/// `decaps_core::decaps_core` with `StreamingPassesX4`, single thread.
pub fn f251_decaps(sk: &F251Sk, ct: &[u8], s: Sampler, solver: Solver) -> [u8; 32] {
    prof::mark("start");
    let params = sk.params;
    let (n, v, o, k, re) = (params.n, params.n - params.o, params.o, params.k, params.r_e);
    let tn = T * n;
    let mp = pad32(tn);
    let ss_rej = domain::shake256_32(domain::REJ, params.id, &[&sk.pk_hash, &sk.s_rej, ct]);

    let c_mat: Vec<Fp> = ct.iter().map(|&b| Fp::new_checked(b)).collect();
    let mut sl_t = vec![Fp::ZERO; v * o];
    let mut sr_t = vec![Fp::ZERO; v * o];
    for r in 0..v {
        for c in 0..o {
            sl_t[c * v + r] = sk.s_l[r * o + c];
            sr_t[c * v + r] = sk.s_r[r * o + c];
        }
    }
    prof::mark("setup, ss_rej");
    // Step 1: T = S_L^T C_top + C_bot, Y = T [S_R; I]
    let mut acc_n = vec![0u32; n];
    let mut t_mat = vec![Fp::ZERO; o * n];
    for i in 0..o {
        for j in 0..n {
            acc_n[j] = c_mat[(v + i) * n + j].value() as u32;
        }
        for kk in 0..v {
            axpy_u32(&mut acc_n, sl_t[i * v + kk].value(), &c_mat[kk * n..(kk + 1) * n]);
        }
        for j in 0..n {
            t_mat[i * n + j] = Fp::from_u32(acc_n[j]);
        }
    }
    let mut y = vec![Fp::ZERO; o * o];
    let mut yt = vec![Fp::ZERO; o * o];
    for i in 0..o {
        let t_row = &t_mat[i * n..(i + 1) * n];
        for j in 0..o {
            let val = dot_fp(&t_row[..v], &sr_t[j * v..(j + 1) * v]) + t_row[v + j];
            y[i * o + j] = val;
            yt[j * o + i] = val;
        }
    }
    prof::mark("T, Y");
    // Step 2: kernels
    let mut ns_r = vec![Fp::ZERO; T * o];
    let mut ns_l = vec![Fp::ZERO; T * o];
    let mut wfp = vec![Fp::ZERO; o * o + 2 * o];
    let mut wu8 = vec![0u8; 2 * o + o * o + T];
    let has_r = decaps_core::ct_right_nullspace(&y, o, o, T, &mut ns_r, &mut wfp, &mut wu8);
    let has_l = decaps_core::ct_right_nullspace(&yt, o, o, T, &mut ns_l, &mut wfp, &mut wu8);
    prof::mark("kernels");
    let mut xs = vec![Fp::ZERO; tn];
    let mut ys = vec![Fp::ZERO; tn];
    for j in 0..T {
        let w = &ns_r[j * o..(j + 1) * o];
        for row in 0..v {
            xs[j * n + row] = dot_fp(&sk.s_r[row * o..(row + 1) * o], w);
        }
        xs[j * n + v..(j + 1) * n].copy_from_slice(w);
        let z = &ns_l[j * o..(j + 1) * o];
        for row in 0..v {
            ys[j * n + row] = dot_fp(&sk.s_l[row * o..(row + 1) * o], z);
        }
        ys[j * n + v..(j + 1) * n].copy_from_slice(z);
    }
    // right-hand sides
    let mut rhs_r = vec![Fp::ZERO; tn];
    let mut rhs_l = vec![Fp::ZERO; tn];
    for j in 0..T {
        let x = &xs[j * n..(j + 1) * n];
        for row in 0..n {
            rhs_r[j * n + row] = dot_fp(&c_mat[row * n..(row + 1) * n], x);
        }
        let yv = &ys[j * n..(j + 1) * n];
        acc_n.fill(0);
        for row in 0..n {
            axpy_u32(&mut acc_n, yv[row].value(), &c_mat[row * n..(row + 1) * n]);
        }
        for col in 0..n {
            rhs_l[j * n + col] = Fp::from_u32(acc_n[col]);
        }
    }
    prof::mark("lifts, rhs");
    // Step 3 (pass 1)
    let mut ex = Expander::new(params);
    let (mut a_right, mut a_left, mut cols_r, mut cols_l);
    let (mut acm_r, mut acm_l);
    if solver == Solver::Crate {
        a_right = vec![Fp::ZERO; tn * k];
        a_left = vec![Fp::ZERO; tn * k];
        cols_r = vec![Fp::ZERO; k * tn];
        cols_l = vec![Fp::ZERO; k * tn];
        acm_r = Vec::new();
        acm_l = Vec::new();
    } else {
        a_right = Vec::new();
        a_left = Vec::new();
        cols_r = Vec::new();
        cols_l = Vec::new();
        acm_r = vec![0u8; (k + 1) * mp];
        acm_l = vec![0u8; (k + 1) * mp];
    }
    let mut idx = 0;
    while idx < k {
        let lanes = f251_expand(params, &sk.pk_seed, idx, &mut ex, s);
        prof::mark("expand M_i (SHAKE128 x4)");
        for lane in 0..lanes {
            let id = idx + lane;
            let (l, p, q) = f251_blocks(params, &ex.bufs[lane]);
            let rb = &sk.r_blocks[id * o * o..(id + 1) * o * o];
            let (cr, cl) = if solver == Solver::Crate {
                (&mut cols_r[id * tn..(id + 1) * tn], &mut cols_l[id * tn..(id + 1) * tn])
            } else {
                (as_fp_mut(&mut acm_r[id * mp..id * mp + tn]), as_fp_mut(&mut acm_l[id * mp..id * mp + tn]))
            };
            decaps_core::columns_from_blocks(params, l, p, q, rb, &xs, &ys, cr, cl, &mut acc_n);
        }
        prof::mark("pass 1 columns");
        idx += lanes;
    }
    prof::mark("pass 1 columns");
    // Step 4: solves
    let mut r1 = vec![Fp::ZERO; k];
    let mut r2 = vec![Fp::ZERO; k];
    let (ok1, ok2);
    if solver == Solver::Crate {
        for col in 0..k {
            for row in 0..tn {
                a_right[row * k + col] = cols_r[col * tn + row];
                a_left[row * k + col] = cols_l[col * tn + row];
            }
        }
        prof::mark("pass 1 columns");
        let mut work = vec![Fp::ZERO; (tn + 1) * (k + 1)];
        ok1 = decaps_core::ct_solve_unique(&a_right, &rhs_r, tn, k, &mut r1, &mut work);
        ok2 = decaps_core::ct_solve_unique(&a_left, &rhs_l, tn, k, &mut r2, &mut work);
    } else {
        for (d, x) in acm_r[k * mp..k * mp + tn].iter_mut().zip(&rhs_r) {
            *d = x.value();
        }
        for (d, x) in acm_l[k * mp..k * mp + tn].iter_mut().zip(&rhs_l) {
            *d = x.value();
        }
        let mut gs = GjScratch::new(mp, k + 1, Fp::ZERO);
        // SAFETY: no target features involved.
        unsafe {
            ok1 = solve_colmajor::<F251Col>(&mut acm_r, mp, tn, k, as_bytes_mut(&mut r1), &mut gs);
            ok2 = solve_colmajor::<F251Col>(&mut acm_l, mp, tn, k, as_bytes_mut(&mut r2), &mut gs);
        }
    }
    prof::mark("solve");
    // Step 5 (pass 2)
    let mut acc1 = vec![0u32; n * n];
    let mut acc2 = vec![0u32; n * n];
    let mut idx = 0;
    while idx < k {
        let lanes = f251_expand(params, &sk.pk_seed, idx, &mut ex, s);
        prof::mark("expand M_i (SHAKE128 x4)");
        for lane in 0..lanes {
            let id = idx + lane;
            let (l, p, q) = f251_blocks(params, &ex.bufs[lane]);
            let rb = &sk.r_blocks[id * o * o..(id + 1) * o * o];
            decaps_core::accumulate_blocks(params, l, p, q, rb, r1[id].value(), r2[id].value(), &mut acc1, &mut acc2);
        }
        prof::mark("pass 2 accumulate");
        idx += lanes;
    }
    // Step 6: FO re-encryption checks A (row-major) and B (column-major) per branch
    let verify = |r_hat: &[Fp], acc: &[u32]| -> (u8, u8) {
        let nr = n * re;
        let mut up = vec![Fp::ZERO; nr];
        let mut vp = vec![Fp::ZERO; nr];
        let mut xe = domain::shake256(domain::E, params.id);
        xe.update(&sk.pk_hash);
        for x in r_hat {
            xe.update(&[x.value()]);
        }
        xe.squeeze_fp_secret_ct(&mut up);
        xe.squeeze_fp_secret_ct(&mut vp);
        let mut diff = 0u8;
        for i in 0..n {
            for j in 0..n {
                let e = dot_fp(&up[i * re..(i + 1) * re], &vp[j * re..(j + 1) * re]);
                let eh = c_mat[i * n + j] - Fp::from_u32(acc[i * n + j]);
                diff |= e.value() ^ eh.value();
            }
        }
        let nb = opaque(n);
        let mut diff_b = 0u8;
        for j in 0..nb {
            for i in 0..nb {
                let e = dot_fp(&up[i * re..(i + 1) * re], &vp[j * re..(j + 1) * re]);
                let eh = c_mat[i * n + j] - Fp::from_u32(acc[i * n + j]);
                diff_b |= e.value() ^ eh.value();
            }
        }
        (zero_mask(diff), zero_mask(diff_b))
    };
    let (a1, b1) = verify(&r1, &acc1);
    let (a2, b2) = verify(&r2, &acc2);
    prof::mark("FO checks");
    // Step 7/8: decision, selection, shared secret
    let ok1 = has_r & ok1 & a1 & b1;
    let ok2 = has_l & ok2 & a2 & b2;
    let sel = opaque(ok1);
    for i in 0..k {
        r1[i] = Fp::ct_select(r1[i], r2[i], sel);
    }
    let any = opaque(ok1 | ok2);
    let mut xs_ss = domain::shake256(domain::SS, params.id);
    xs_ss.update(&sk.pk_hash);
    for x in &r1 {
        xs_ss.update(&[x.value()]);
    }
    xs_ss.update(ct);
    let ss_ok = xs_ss.squeeze_32();
    prof::mark("decide, shared secret");
    core::array::from_fn(|i| (ss_ok[i] & any) | (ss_rej[i] & !any))
}

fn as_bytes_mut(x: &mut [Fp]) -> &mut [u8] {
    // SAFETY: `Fp` is `#[repr(transparent)]` over `u8`; the solver writes canonical values.
    unsafe { core::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, x.len()) }
}

// ---------------------------------------------------------------- GF(2^8) skeleton
pub struct GfPk {
    pub params: Params,
    pub pk_seed: [u8; 32],
    pub r_blocks: Vec<u8>,
    /// `id || pk_seed || R_0 .. R_{K-1}` (the layout of `PublicKey::to_bytes`).
    pub bytes: Vec<u8>,
}

pub struct GfSk {
    pub params: Params,
    pub s_l: Vec<u8>,
    pub s_r: Vec<u8>,
    pub s_rej: [u8; 96],
    pub pk_hash: [u8; 32],
    pub pk: GfPk,
}

#[inline(always)]
fn gf_expand(params: Params, pk_seed: &[u8; 32], idx: usize, bufs: &mut [Vec<u8>; 4]) -> usize {
    let len = lpq_len(params);
    if idx + 3 < params.k {
        let ins = [0usize, 1, 2, 3].map(|l| domain::pub_input(params.id, pk_seed, idx + l));
        let mut x4 = Shake128x4::new_absorbed_short([&ins[0], &ins[1], &ins[2], &ins[3]]);
        let [b0, b1, b2, b3] = bufs;
        x4.squeeze_4([&mut b0[..len], &mut b1[..len], &mut b2[..len], &mut b3[..len]]);
        4
    } else {
        let mut x: Shake128 = domain::shake128(domain::PUB, params.id);
        x.update(pk_seed);
        x.update(&(idx as u32).to_le_bytes());
        x.squeeze(&mut bufs[0][..len]);
        1
    }
}

#[inline(always)]
fn xor_into(dst: &mut [u8], src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d ^= s;
    }
}

#[inline(always)]
fn or_all(x: &[u8]) -> u8 {
    x.iter().fold(0u8, |a, &b| a | b)
}

/// `c ^= [[L, P], [Q, R]]` from the flat accumulators `acc = L || P || Q` and `acc_r = R`.
#[inline(always)]
fn xor_blocks(c: &mut [u8], acc: &[u8], acc_r: &[u8], n: usize, v: usize, o: usize) {
    let (l, rest) = acc.split_at(v * v);
    let (p, q) = rest.split_at(v * o);
    for row in 0..v {
        xor_into(&mut c[row * n..row * n + v], &l[row * v..(row + 1) * v]);
        xor_into(&mut c[row * n + v..(row + 1) * n], &p[row * o..(row + 1) * o]);
    }
    for row in 0..o {
        xor_into(&mut c[(v + row) * n..(v + row) * n + v], &q[row * v..(row + 1) * v]);
        xor_into(&mut c[(v + row) * n + v..(v + row + 1) * n], &acc_r[row * o..(row + 1) * o]);
    }
}

/// Three disjoint `n`-byte parts of a column.
#[inline(always)]
fn split3(col: &mut [u8], n: usize) -> [&mut [u8]; 3] {
    let (a, rest) = col.split_at_mut(n);
    let (b, rest) = rest.split_at_mut(n);
    [a, b, &mut rest[..n]]
}

/// `dst row i (stride, len bytes) ^= tabs[i] * src`, three rows per source pass.
#[inline(always)]
unsafe fn madd_rows<B: GfOps>(dst: &mut [u8], stride: usize, len: usize, tabs: &[B::Tab], src: &[u8]) {
    let rows = tabs.len();
    let src = &src[..len];
    let mut i = 0;
    while i + 3 <= rows {
        let (a, rest) = dst[i * stride..].split_at_mut(stride);
        let (b, rest) = rest.split_at_mut(stride);
        unsafe { B::madd3(&mut a[..len], &mut b[..len], &mut rest[..len], [tabs[i], tabs[i + 1], tabs[i + 2]], src) };
        i += 3;
    }
    while i < rows {
        unsafe { B::madd(&mut dst[i * stride..i * stride + len], tabs[i], src) };
        i += 1;
    }
}

/// `madd3` of one source into the same `[lo, hi)` range of the three parts.
#[inline(always)]
unsafe fn madd3_at<B: GfOps>(d: &mut [&mut [u8]; 3], lo: usize, hi: usize, t: [B::Tab; 3], src: &[u8]) {
    let [d0, d1, d2] = d;
    unsafe { B::madd3(&mut d0[lo..hi], &mut d1[lo..hi], &mut d2[lo..hi], t, src) }
}

/// KeyGen over GF(2^8) (untimed): `R_i = (S_L^T L_i + Q_i) S_R + S_L^T P_i` (characteristic 2:
/// the sign of the F_251 formula disappears).
#[inline(always)]
unsafe fn gf_keygen<B: GfOps>(params: Params, seed: &[u8; 96]) -> (GfPk, GfSk) {
    let (v, o, k) = (params.n - params.o, params.o, params.k);
    let pk_seed = domain::shake256_32(domain::PKSEED, params.id, &[&seed[..32]]);
    let mut xof = domain::shake256(domain::KEYGEN, params.id);
    xof.update(&pk_seed);
    xof.update(&seed[32..]);
    let s_rej = xof.squeeze_96();
    let mut s_l = vec![0u8; v * o];
    xof.squeeze(&mut s_l);
    let mut s_r = vec![0u8; v * o];
    xof.squeeze(&mut s_r);
    let mut sl_t = vec![0u8; o * v];
    unsafe { B::transpose(&s_l, v, o, o, &mut sl_t, v) };
    let mut r_blocks = vec![0u8; k * o * o];
    let mut bufs: [Vec<u8>; 4] = core::array::from_fn(|_| vec![0u8; lpq_len(params)]);
    let mut tmp = vec![0u8; o * v];
    let mut tb = vec![unsafe { B::tab(0) }; v];
    let mut idx = 0;
    while idx < k {
        let lanes = gf_expand(params, &pk_seed, idx, &mut bufs);
        for lane in 0..lanes {
            let (l, rest) = bufs[lane].split_at(v * v);
            let (p, q) = rest.split_at(v * o);
            let r = &mut r_blocks[(idx + lane) * o * o..(idx + lane + 1) * o * o];
            tmp.copy_from_slice(&q[..o * v]);
            for i in 0..o {
                unsafe {
                    B::tabs(&sl_t[i * v..(i + 1) * v], &mut tb);
                    for kk in 0..v {
                        B::madd(&mut tmp[i * v..(i + 1) * v], tb[kk], &l[kk * v..(kk + 1) * v]);
                    }
                }
            }
            r.fill(0);
            for i in 0..o {
                let ri = &mut r[i * o..(i + 1) * o];
                unsafe {
                    B::tabs(&tmp[i * v..(i + 1) * v], &mut tb);
                    for kk in 0..v {
                        B::madd(ri, tb[kk], &s_r[kk * o..(kk + 1) * o]);
                    }
                    B::tabs(&sl_t[i * v..(i + 1) * v], &mut tb);
                    for kk in 0..v {
                        B::madd(ri, tb[kk], &p[kk * o..(kk + 1) * o]);
                    }
                }
            }
        }
        idx += lanes;
    }
    let mut bytes = Vec::with_capacity(33 + r_blocks.len());
    bytes.push(params.id);
    bytes.extend_from_slice(&pk_seed);
    bytes.extend_from_slice(&r_blocks);
    let pk_hash = domain::shake256_32(domain::PKHASH, params.id, &[&bytes]);
    let pk = GfPk { params, pk_seed, r_blocks: r_blocks.clone(), bytes: bytes.clone() };
    let sk = GfSk { params, s_l, s_r, s_rej, pk_hash, pk: GfPk { params, pk_seed, r_blocks, bytes } };
    (pk, sk)
}

/// Encapsulation over GF(2^8): the steps of `encaps_deterministic`. `E = U V^T` as rows
/// `E[i,:] = sum_l U[i][l] V^T[l,:]` (one prepared multiplier per entry of U), and
/// `sum_i r_i M_i` as two flat accumulators (`L || P || Q` and `R`) with one multiplier per form.
#[inline(always)]
unsafe fn gf_encaps<B: GfOps>(pk: &GfPk, seed: &[u8; 96]) -> (Vec<u8>, [u8; 32]) {
    prof::mark("start");
    let params = pk.params;
    let (n, v, o, k, re) = (params.n, params.n - params.o, params.o, params.k, params.r_e);
    // `PublicKey::hash` serializes the key first
    let pk_hash = domain::shake256_32(domain::PKHASH, params.id, &[&pk.bytes.clone()]);
    prof::mark("pk hash");
    let mut xr = domain::shake256(domain::R, params.id);
    xr.update(&pk_hash);
    xr.update(seed);
    let mut r = vec![0u8; k];
    xr.squeeze(&mut r);
    let mut xe = domain::shake256(domain::E, params.id);
    xe.update(&pk_hash);
    xe.update(&r);
    let mut u = vec![0u8; n * re];
    xe.squeeze(&mut u);
    let mut vv = vec![0u8; n * re];
    xe.squeeze(&mut vv);
    prof::mark("r, U, V (SHAKE256)");
    let mut vt = vec![0u8; re * n];
    unsafe { B::transpose(&vv, n, re, re, &mut vt, n) };
    let mut c = vec![0u8; n * n];
    let mut tb = vec![unsafe { B::tab(0) }; re];
    for i in 0..n {
        let row = &mut c[i * n..(i + 1) * n];
        unsafe {
            B::tabs(&u[i * re..(i + 1) * re], &mut tb);
            for l in 0..re {
                B::madd(row, tb[l], &vt[l * n..(l + 1) * n]);
            }
        }
    }
    prof::mark("E = U V^T");
    let lpq = lpq_len(params);
    let mut acc = vec![0u8; lpq];
    let mut acc_r = vec![0u8; o * o];
    let mut bufs: [Vec<u8>; 4] = core::array::from_fn(|_| vec![0u8; lpq]);
    let mut idx = 0;
    while idx < k {
        let lanes = gf_expand(params, &pk.pk_seed, idx, &mut bufs);
        prof::mark("expand M_i (SHAKE128 x4)");
        for lane in 0..lanes {
            let id = idx + lane;
            unsafe {
                let t = B::tab(r[id]);
                B::madd(&mut acc, t, &bufs[lane][..lpq]);
                B::madd(&mut acc_r, t, &pk.r_blocks[id * o * o..(id + 1) * o * o]);
            }
        }
        prof::mark("sum r_i M_i");
        idx += lanes;
    }
    xor_blocks(&mut c, &acc, &acc_r, n, v, o);
    let ss = domain::shake256_32(domain::SS, params.id, &[&pk_hash, &r, &c]);
    prof::mark("C, shared secret");
    (c, ss)
}

/// FO re-encryption checks of one branch: A row by row (`E'[i,:]` from rows of `V'^T`), B
/// column by column (`E'^T[j,:]` from rows of `U'^T`, against `Ehat^T`), each its own loop and
/// accumulator as in `decaps_core`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gf_verify<B: GfOps>(
    params: Params,
    pk_hash: &[u8; 32],
    c: &[u8],
    r_hat: &[u8],
    acc: &[u8],
    acc_r: &[u8],
    tb: &mut [B::Tab],
) -> (u8, u8) {
    let (n, v, o, re) = (params.n, params.n - params.o, params.o, params.r_e);
    let mut xe = domain::shake256(domain::E, params.id);
    xe.update(pk_hash);
    xe.update(r_hat);
    let mut up = vec![0u8; n * re];
    xe.squeeze(&mut up);
    let mut vp = vec![0u8; n * re];
    xe.squeeze(&mut vp);
    let mut ehat = c.to_vec();
    xor_blocks(&mut ehat, acc, acc_r, n, v, o);
    let mut row = vec![0u8; n];
    // check A
    let mut vt = vec![0u8; re * n];
    unsafe { B::transpose(&vp, n, re, re, &mut vt, n) };
    let mut diff = 0u8;
    for i in 0..n {
        row.copy_from_slice(&ehat[i * n..(i + 1) * n]);
        unsafe {
            B::tabs(&up[i * re..(i + 1) * re], &mut tb[..re]);
            for l in 0..re {
                B::madd(&mut row, tb[l], &vt[l * n..(l + 1) * n]);
            }
        }
        diff |= or_all(&row);
    }
    // check B
    let mut ut = vec![0u8; re * n];
    unsafe { B::transpose(&up, n, re, re, &mut ut, n) };
    let mut eht = vec![0u8; n * n];
    unsafe { B::transpose(&ehat, n, n, n, &mut eht, n) };
    let nb = opaque(n);
    let mut diff_b = 0u8;
    for j in 0..nb {
        row.copy_from_slice(&eht[j * n..(j + 1) * n]);
        unsafe {
            B::tabs(&vp[j * re..(j + 1) * re], &mut tb[..re]);
            for l in 0..re {
                B::madd(&mut row, tb[l], &ut[l * n..(l + 1) * n]);
            }
        }
        diff_b |= or_all(&row);
    }
    (zero_mask(diff), zero_mask(diff_b))
}

/// Decapsulation over GF(2^8): the steps of `decaps_core` in the same order.
///
/// Scalar x vector forms (every backend): `T = S_L^T C_top + C_bot` (rows of C times entries of
/// `S_L`), the lifts `S_R w` (columns of `S_R`), `y^T C` and `y^T M_i` (rows times entries of
/// y, three kernel vectors per source pass), pass 2, the FO checks, and the column-major
/// Gauss-Jordan. Where F_251 uses dot products (`Y`, `C x`, `M_i x`) a `NATIVE_VV` backend uses
/// `dot3`; the others use `Y[i,:] = T[i,v:] + sum_k T[i][k] S_R[k,:]` and transposed operands
/// (`C^T`, `L_i^T`, `P_i^T`, `Q_i^T`, `R_i^T`) with the 3n prepared multipliers of the x_j.
#[inline(always)]
unsafe fn gf_decaps<B: GfOps>(sk: &GfSk, ct: &[u8]) -> [u8; 32] {
    prof::mark("start");
    let params = sk.params;
    let (n, v, o, k, re) = (params.n, params.n - params.o, params.o, params.k, params.r_e);
    let (tn, op) = (T * n, pad32(o));
    let mp = pad32(tn);
    let ss_rej = domain::shake256_32(domain::REJ, params.id, &[&sk.pk_hash, &sk.s_rej, ct]);
    let c = ct;
    let z = unsafe { B::tab(0) };
    let mut tb = vec![z; n.max(re)];
    let mut sl_t = vec![0u8; o * v];
    unsafe { B::transpose(&sk.s_l, v, o, o, &mut sl_t, v) };
    let mut sr_t = vec![0u8; o * v];
    unsafe { B::transpose(&sk.s_r, v, o, o, &mut sr_t, v) };

    prof::mark("setup, ss_rej");
    // Step 1: T = S_L^T C_top + C_bot (o x n), Y = T [S_R; I] (o x o, stride op)
    let mut tm = c[v * n..].to_vec();
    for kk in 0..v {
        unsafe {
            B::tabs(&sk.s_l[kk * o..(kk + 1) * o], &mut tb[..o]);
            madd_rows::<B>(&mut tm, n, n, &tb[..o], &c[kk * n..(kk + 1) * n]);
        }
    }
    let mut y = vec![0u8; o * op];
    if B::NATIVE_VV {
        for i in 0..o {
            let trow = &tm[i * n..(i + 1) * n];
            let mut j = 0;
            while j < o {
                let (j1, j2) = ((j + 1).min(o - 1), (j + 2).min(o - 1));
                let d = unsafe { B::dot3(&trow[..v], &sr_t[j * v..(j + 1) * v], &sr_t[j1 * v..(j1 + 1) * v], &sr_t[j2 * v..(j2 + 1) * v]) };
                for (q, jj) in [j, j + 1, j + 2].into_iter().enumerate() {
                    if jj < o {
                        y[i * op + jj] = d[q] ^ trow[v + jj];
                    }
                }
                j += 3;
            }
        }
    } else {
        for i in 0..o {
            y[i * op..i * op + o].copy_from_slice(&tm[i * n + v..(i + 1) * n]);
        }
        let mut colv = vec![0u8; o];
        for kk in 0..v {
            for i in 0..o {
                colv[i] = tm[i * n + kk];
            }
            unsafe {
                B::tabs(&colv, &mut tb[..o]);
                madd_rows::<B>(&mut y, op, o, &tb[..o], &sk.s_r[kk * o..(kk + 1) * o]);
            }
        }
    }
    let mut yt = vec![0u8; o * op];
    unsafe { B::transpose(&y, o, o, op, &mut yt, op) };

    prof::mark("T, Y");
    // Step 2: kernels. Column-major input: rows of Y^T are the columns of Y.
    let mut gs = GjScratch::new(mp.max(op), (k + 1).max(o), z);
    let mut ns_r = vec![0u8; T * o];
    let mut ns_l = vec![0u8; T * o];
    let has_r = unsafe { nullspace_colmajor::<B>(&mut yt, op, o, T, &mut ns_r, &mut gs) };
    let has_l = unsafe { nullspace_colmajor::<B>(&mut y, op, o, T, &mut ns_l, &mut gs) };
    prof::mark("kernels");
    // lifts x_j = [S_R w_j; w_j], y_j = [S_L z_j; z_j]
    let mut xs = vec![0u8; tn];
    let mut ys = vec![0u8; tn];
    for j in 0..T {
        for (vecs, ns, m_t) in [(&mut xs, &ns_r, &sr_t), (&mut ys, &ns_l, &sl_t)] {
            let w = &ns[j * o..(j + 1) * o];
            let x = &mut vecs[j * n..(j + 1) * n];
            unsafe {
                B::tabs(w, &mut tb[..o]);
                for cc in 0..o {
                    B::madd(&mut x[..v], tb[cc], &m_t[cc * v..(cc + 1) * v]);
                }
            }
            x[v..].copy_from_slice(w);
        }
    }
    let mut ytab = vec![z; tn];
    unsafe { B::tabs(&ys, &mut ytab) };
    let mut xtab = Vec::new();
    if !B::NATIVE_VV {
        xtab = vec![z; tn];
        unsafe { B::tabs(&xs, &mut xtab) };
    }

    // column-major systems: column i (< K) at i*mp, right-hand side at K*mp, rows tn..mp zero
    let mut a_r = vec![0u8; (k + 1) * mp];
    let mut a_l = vec![0u8; (k + 1) * mp];
    {
        let mut d = split3(&mut a_r[k * mp..], n);
        if B::NATIVE_VV {
            for row in 0..n {
                let s = unsafe { B::dot3(&c[row * n..(row + 1) * n], &xs[..n], &xs[n..2 * n], &xs[2 * n..]) };
                for q in 0..3 {
                    d[q][row] = s[q];
                }
            }
        } else {
            let mut ctr = vec![0u8; n * n];
            unsafe { B::transpose(c, n, n, n, &mut ctr, n) };
            for col in 0..n {
                unsafe { madd3_at::<B>(&mut d, 0, n, [xtab[col], xtab[n + col], xtab[2 * n + col]], &ctr[col * n..(col + 1) * n]) };
            }
        }
        let mut d = split3(&mut a_l[k * mp..], n);
        for row in 0..n {
            unsafe { madd3_at::<B>(&mut d, 0, n, [ytab[row], ytab[n + row], ytab[2 * n + row]], &c[row * n..(row + 1) * n]) };
        }
    }

    prof::mark("lifts, rhs");
    // Step 3 (pass 1): column i of each system from M_i
    let lpq = lpq_len(params);
    let mut bufs: [Vec<u8>; 4] = core::array::from_fn(|_| vec![0u8; lpq]);
    let (mut lt, mut pt, mut qt, mut rt) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    if !B::NATIVE_VV {
        (lt, pt, qt, rt) = (vec![0u8; v * v], vec![0u8; o * v], vec![0u8; v * o], vec![0u8; o * o]);
    }
    let mut idx = 0;
    while idx < k {
        let lanes = gf_expand(params, &sk.pk.pk_seed, idx, &mut bufs);
        prof::mark("expand M_i (SHAKE128 x4)");
        for lane in 0..lanes {
            let id = idx + lane;
            let (l, rest) = bufs[lane].split_at(v * v);
            let (p, q) = rest.split_at(v * o);
            let rb = &sk.pk.r_blocks[id * o * o..(id + 1) * o * o];
            // left: y_j^T M_i
            let mut d = split3(&mut a_l[id * mp..], n);
            for row in 0..v {
                let t3 = [ytab[row], ytab[n + row], ytab[2 * n + row]];
                unsafe {
                    madd3_at::<B>(&mut d, 0, v, t3, &l[row * v..(row + 1) * v]);
                    madd3_at::<B>(&mut d, v, n, t3, &p[row * o..(row + 1) * o]);
                }
            }
            for row in 0..o {
                let t3 = [ytab[v + row], ytab[n + v + row], ytab[2 * n + v + row]];
                unsafe {
                    madd3_at::<B>(&mut d, 0, v, t3, &q[row * v..(row + 1) * v]);
                    madd3_at::<B>(&mut d, v, n, t3, &rb[row * o..(row + 1) * o]);
                }
            }
            // right: M_i x_j
            let mut d = split3(&mut a_r[id * mp..], n);
            if B::NATIVE_VV {
                let (x0, x1, x2) = (&xs[..n], &xs[n..2 * n], &xs[2 * n..]);
                for row in 0..v {
                    let a = unsafe { B::dot3(&l[row * v..(row + 1) * v], &x0[..v], &x1[..v], &x2[..v]) };
                    let b = unsafe { B::dot3(&p[row * o..(row + 1) * o], &x0[v..], &x1[v..], &x2[v..]) };
                    for qq in 0..3 {
                        d[qq][row] = a[qq] ^ b[qq];
                    }
                }
                for row in 0..o {
                    let a = unsafe { B::dot3(&q[row * v..(row + 1) * v], &x0[..v], &x1[..v], &x2[..v]) };
                    let b = unsafe { B::dot3(&rb[row * o..(row + 1) * o], &x0[v..], &x1[v..], &x2[v..]) };
                    for qq in 0..3 {
                        d[qq][v + row] = a[qq] ^ b[qq];
                    }
                }
            } else {
                unsafe { B::transpose(l, v, v, v, &mut lt, v) };
                unsafe { B::transpose(p, v, o, o, &mut pt, v) };
                unsafe { B::transpose(&q[..o * v], o, v, v, &mut qt, o) };
                unsafe { B::transpose(rb, o, o, o, &mut rt, o) };
                for cc in 0..v {
                    let t3 = [xtab[cc], xtab[n + cc], xtab[2 * n + cc]];
                    unsafe {
                        madd3_at::<B>(&mut d, 0, v, t3, &lt[cc * v..(cc + 1) * v]);
                        madd3_at::<B>(&mut d, v, n, t3, &qt[cc * o..(cc + 1) * o]);
                    }
                }
                for cc in 0..o {
                    let t3 = [xtab[v + cc], xtab[n + v + cc], xtab[2 * n + v + cc]];
                    unsafe {
                        madd3_at::<B>(&mut d, 0, v, t3, &pt[cc * v..(cc + 1) * v]);
                        madd3_at::<B>(&mut d, v, n, t3, &rt[cc * o..(cc + 1) * o]);
                    }
                }
            }
        }
        prof::mark("pass 1 columns");
        idx += lanes;
    }

    prof::mark("pass 1 columns");
    // Step 4: solves
    let mut r1 = vec![0u8; k];
    let mut r2 = vec![0u8; k];
    let ok1 = unsafe { solve_colmajor::<Gf<B>>(&mut a_r, mp, tn, k, &mut r1, &mut gs) };
    let ok2 = unsafe { solve_colmajor::<Gf<B>>(&mut a_l, mp, tn, k, &mut r2, &mut gs) };

    prof::mark("solve");
    // Step 5 (pass 2)
    let mut acc1 = vec![0u8; lpq];
    let mut acc2 = vec![0u8; lpq];
    let mut acc1r = vec![0u8; o * o];
    let mut acc2r = vec![0u8; o * o];
    let mut idx = 0;
    while idx < k {
        let lanes = gf_expand(params, &sk.pk.pk_seed, idx, &mut bufs);
        prof::mark("expand M_i (SHAKE128 x4)");
        for lane in 0..lanes {
            let id = idx + lane;
            let rb = &sk.pk.r_blocks[id * o * o..(id + 1) * o * o];
            unsafe {
                let (t1, t2) = (B::tab(r1[id]), B::tab(r2[id]));
                B::madd(&mut acc1, t1, &bufs[lane]);
                B::madd(&mut acc2, t2, &bufs[lane]);
                B::madd(&mut acc1r, t1, rb);
                B::madd(&mut acc2r, t2, rb);
            }
        }
        prof::mark("pass 2 accumulate");
        idx += lanes;
    }

    // Step 6: FO checks
    let (a1, b1) = unsafe { gf_verify::<B>(params, &sk.pk_hash, c, &r1, &acc1, &acc1r, &mut tb) };
    let (a2, b2) = unsafe { gf_verify::<B>(params, &sk.pk_hash, c, &r2, &acc2, &acc2r, &mut tb) };

    prof::mark("FO checks");
    // Steps 7-8
    let ok1 = has_r & ok1 & a1 & b1;
    let ok2 = has_l & ok2 & a2 & b2;
    let sel = opaque(ok1);
    for i in 0..k {
        r1[i] = (r1[i] & sel) | (r2[i] & !sel);
    }
    let any = opaque(ok1 | ok2);
    let mut xs_ss = domain::shake256(domain::SS, params.id);
    xs_ss.update(&sk.pk_hash);
    xs_ss.update(&r1);
    xs_ss.update(ct);
    let ss_ok = xs_ss.squeeze_32();
    prof::mark("decide, shared secret");
    core::array::from_fn(|i| (ss_ok[i] & any) | (ss_rej[i] & !any))
}

/// Fixed-schedule elimination as the `gj` rows of the kernel benchmark, on rows padded to a
/// multiple of 32 bytes: every row operation is a whole number of vectors, starting at the
/// 32-byte block that holds the pivot column (no tail path).
#[inline(always)]
unsafe fn gj_fixed_padded<B: GfOps>(a: &mut [u8], base: &[u8], m: usize, wp: usize, k: usize) {
    a.copy_from_slice(base);
    let mut piv = vec![0u8; wp];
    for c in 0..k {
        let c0 = c & !31;
        piv[c0..].copy_from_slice(&a[c * wp + c0..(c + 1) * wp]);
        for i in 0..m {
            if i != c {
                let f = a[i * wp + c];
                unsafe { B::madd(&mut a[i * wp + c0..(i + 1) * wp], B::tab(f), &piv[c0..]) };
            }
        }
    }
    std::hint::black_box(&a);
}

// ---------------------------------------------------------------- backend registry
pub type SolveFn = fn(&mut [u8], usize, usize, usize, &mut [u8]) -> u8;
pub type KeygenFn = fn(Params, &[u8; 96]) -> (GfPk, GfSk);
pub type EncapsFn = fn(&GfPk, &[u8; 96]) -> (Vec<u8>, [u8; 32]);
pub type FixedFn = fn(&mut [u8], &[u8], usize, usize, usize);

/// One GF(2^8) backend, entered through functions compiled with its target features.
pub struct GfImpl {
    pub name: &'static str,
    pub keygen: KeygenFn,
    pub encaps: EncapsFn,
    pub decaps: fn(&GfSk, &[u8]) -> [u8; 32],
    pub solve: SolveFn,
    pub fixed_padded: FixedFn,
    pub self_test: fn(&mut crate::Rng),
    /// Timed in the e2e table (the portable backend is a correctness reference only).
    pub timed: bool,
}

// The five wrappers that handle secrets (kg, en, de, so, fx) stay `#[inline(never)]`: one call
// per operation, and they keep their own symbols for the constant-time audit in
// scripts/audit_asm.py (--f256-kernels), which audits exactly these functions.
macro_rules! gf_impl {
    ($name:expr, $B:ty, $timed:expr $(, $feat:literal)?) => {{
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        unsafe fn kg(p: Params, s: &[u8; 96]) -> (GfPk, GfSk) { unsafe { gf_keygen::<$B>(p, s) } }
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        unsafe fn en(pk: &GfPk, s: &[u8; 96]) -> (Vec<u8>, [u8; 32]) { unsafe { gf_encaps::<$B>(pk, s) } }
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        unsafe fn de(sk: &GfSk, ct: &[u8]) -> [u8; 32] { unsafe { gf_decaps::<$B>(sk, ct) } }
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        unsafe fn so(a: &mut [u8], mp: usize, m: usize, k: usize, x: &mut [u8]) -> u8 {
            let mut s = GjScratch::new(mp, k + 1, unsafe { <$B as GfOps>::tab(0) });
            unsafe { solve_colmajor::<Gf<$B>>(a, mp, m, k, x, &mut s) }
        }
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        unsafe fn fx(a: &mut [u8], base: &[u8], m: usize, wp: usize, k: usize) { unsafe { gj_fixed_padded::<$B>(a, base, m, wp, k) } }
        $(#[target_feature(enable = $feat)])?
        unsafe fn st(rng: &mut crate::Rng) { gf::self_test_backend::<$B>(rng) }
        // SAFETY (all six): the registry lists this backend only if the CPU has its features.
        GfImpl {
            name: $name,
            keygen: |p, s| unsafe { kg(p, s) },
            encaps: |pk, s| unsafe { en(pk, s) },
            decaps: |sk, ct| unsafe { de(sk, ct) },
            solve: |a, mp, m, k, x| unsafe { so(a, mp, m, k, x) },
            fixed_padded: |a, b, m, wp, k| unsafe { fx(a, b, m, wp, k) },
            self_test: |rng| unsafe { st(rng) },
            timed: $timed,
        }
    }};
}

/// The GF(2^8) backends this CPU runs, best first. `F256_NO_GFNI=1` hides GFNI.
pub fn gf_impls() -> Vec<GfImpl> {
    let mut v = Vec::new();
    #[cfg(target_arch = "aarch64")]
    {
        use crate::gf_neon::Neon;
        v.push(gf_impl!("GF(2^8) NEON TBL + PMULL dot", Neon<true>, true));
        v.push(gf_impl!("GF(2^8) NEON TBL, x86 schedule", Neon<false>, true));
    }
    #[cfg(target_arch = "x86_64")]
    {
        use crate::gf_x86::{Avx2, Gfni};
        let no_gfni = std::env::var_os("F256_NO_GFNI").is_some(); // as in x86.rs
        if !no_gfni && std::arch::is_x86_feature_detected!("gfni") && std::arch::is_x86_feature_detected!("avx2") {
            v.push(gf_impl!("GF(2^8) GFNI (AVX2)", Gfni, true, "avx2,gfni"));
        }
        #[cfg(f256_emulate_gfni)] // correctness checks only: see gf_x86.rs
        if !no_gfni && !std::arch::is_x86_feature_detected!("gfni") && std::arch::is_x86_feature_detected!("avx2") {
            v.push(gf_impl!("GF(2^8) GFNI (AVX2), vgf2p8mulb EMULATED", Gfni, true, "avx2"));
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            v.push(gf_impl!("GF(2^8) PSHUFB (AVX2)", Avx2, true, "avx2"));
        }
    }
    v.push(gf_impl!("GF(2^8) portable scalar", gf::Portable, v.is_empty()));
    v
}

// ---------------------------------------------------------------- the run
fn sh(cmd: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(cmd).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub fn load_average() -> String {
    if let Ok(s) = std::fs::read_to_string("/proc/loadavg") {
        return s.split_whitespace().take(3).collect::<Vec<_>>().join(" ");
    }
    sh("sysctl", &["-n", "vm.loadavg"]).map(|s| s.trim_matches(|c| c == '{' || c == '}' || c == ' ').to_string()).unwrap_or("?".into())
}

pub fn cpu_line() -> String {
    #[cfg(target_arch = "aarch64")]
    {
        let model = sh("sysctl", &["-n", "machdep.cpu.brand_string"])
            .or_else(|| {
                std::fs::read_to_string("/proc/cpuinfo")
                    .ok()?
                    .lines()
                    .find(|l| l.starts_with("model name") || l.starts_with("CPU part"))
                    .map(|l| l.split(':').nth(1).unwrap_or("").trim().to_string())
            })
            .unwrap_or("aarch64".into());
        let f = |b: bool| if b { "yes" } else { "no" };
        format!(
            "{model} | aarch64: NEON yes, PMULL {}, SHA3 {}",
            f(std::arch::is_aarch64_feature_detected!("aes")),
            f(std::arch::is_aarch64_feature_detected!("sha3"))
        )
    }
    #[cfg(target_arch = "x86_64")]
    {
        crate::x86::cpu_line()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        std::env::consts::ARCH.to_string()
    }
}

fn seed96(tag: u8, level: usize) -> [u8; 96] {
    core::array::from_fn(|i| (i as u8).wrapping_mul(29).wrapping_add(tag).wrapping_add(level as u8 * 7))
}

struct Level {
    params: Params,
    pk: kem::PublicKey,
    sk: kem::SecretKey,
    fsk: F251Sk,
    gpk: GfPk,
    gsk: GfSk,
    seed_e: [u8; 96],
    ct: Vec<u8>,
    gct: Vec<u8>,
}

/// Correctness of every skeleton before timing: F_251 skeletons against the real crate (valid
/// and tampered ciphertexts), GF(2^8) round trip and implicit rejection, all GF backends
/// identical (the portable one at L1 only).
fn check(lv: &Level, impls: &[GfImpl], li: usize) {
    let p = lv.params;
    let (real_ct, real_ss) = kem::encaps_deterministic(&lv.pk, &lv.seed_e);
    let real_ct_b = real_ct.to_bytes();
    for s in [Sampler::Scalar, Sampler::Vector] {
        let (c, ss) = f251_encaps(&lv.pk, &lv.seed_e, s);
        assert!(c == real_ct_b && &ss == real_ss.as_bytes(), "{}: F251 skeleton encaps differs from the crate", p.name);
    }
    let mut bad = real_ct_b.clone();
    bad[7] = (bad[7] + 1) % 251;
    let real_bad = kem::decaps(&lv.sk, &kem::Ciphertext::from_bytes(p, &bad).unwrap());
    assert_eq!(kem::decaps(&lv.sk, &real_ct).as_bytes(), real_ss.as_bytes());
    for (s, so) in [(Sampler::Scalar, Solver::Crate), (Sampler::Vector, Solver::Crate), (Sampler::Vector, Solver::ColMajor)] {
        assert_eq!(&f251_decaps(&lv.fsk, &real_ct_b, s, so), real_ss.as_bytes(), "{}: F251 skeleton decaps", p.name);
        assert_eq!(&f251_decaps(&lv.fsk, &bad, s, so), real_bad.as_bytes(), "{}: F251 skeleton implicit rejection", p.name);
    }
    let mut want: Option<(Vec<u8>, [u8; 32], [u8; 32])> = None;
    for g in impls.iter().filter(|g| g.timed || li == 0) {
        if g.timed {
            let (gpk, gsk) = (g.keygen)(p, &seed96(1, li));
            assert!(gpk.bytes == lv.gpk.bytes && gsk.s_l == lv.gsk.s_l, "{}: {} keygen differs", p.name, g.name);
        }
        let gsk = &lv.gsk;
        let (c, ss) = (g.encaps)(&lv.gpk, &lv.seed_e);
        assert_eq!((g.decaps)(gsk, &c), ss, "{}: {} round trip", p.name, g.name);
        let mut badg = c.clone();
        badg[3 * p.n + 5] ^= 0x40;
        let rej = (g.decaps)(gsk, &badg);
        let ss_rej = domain::shake256_32(domain::REJ, p.id, &[&gsk.pk_hash, &gsk.s_rej, &badg]);
        assert_eq!(rej, ss_rej, "{}: {} implicit rejection", p.name, g.name);
        match &want {
            None => want = Some((c, ss, rej)),
            Some(w) => assert!(w.0 == c && w.1 == ss && w.2 == rej, "{}: {} differs from {}", p.name, g.name, impls[0].name),
        }
    }
}

/// Interleaved best-of: each round times every variant once, so load changes hit all alike.
fn time_rounds(rounds: usize, fs: &mut [&mut dyn FnMut()]) -> Vec<(f64, f64)> {
    for f in fs.iter_mut() {
        f();
    }
    let mut t = vec![Vec::with_capacity(rounds); fs.len()];
    for _ in 0..rounds {
        for (i, f) in fs.iter_mut().enumerate() {
            let s = Instant::now();
            f();
            t[i].push(s.elapsed().as_secs_f64() * 1e3);
        }
    }
    t.into_iter()
        .map(|mut v| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (v[0], v[v.len() / 2])
        })
        .collect()
}

pub fn run() {
    let rounds: usize = std::env::var("E2E_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(15);
    let levels: Vec<usize> = std::env::var("E2E_LEVELS")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.trim().parse::<usize>().ok()).filter(|&x| x < 3).collect())
        .unwrap_or(vec![0, 1, 2]);
    println!("== e2e skeleton: BiVine encaps / decaps, single thread ==");
    println!("cpu: {}", cpu_line());
    println!("load average at start: {}", load_average());
    assert!(fsamp::available(), "the vector sampler needs SSSE3");
    self_test_sampler();
    let impls = gf_impls();
    let mut rng = crate::Rng(0x5eed_e2e0_0000_0001);
    for g in &impls {
        (g.self_test)(&mut rng);
    }
    println!("self-test: vector sampler bit-exact; {} GF backends pass the kernel and solver tests", impls.len());
    let timed: Vec<&GfImpl> = impls.iter().filter(|g| g.timed).collect();

    let mut names: Vec<String> = vec![
        "real bivine-kem (std, no parallel)".into(),
        "F251 skeleton, scalar sampler".into(),
        "F251 + vector sampler (baseline)".into(),
        "F251 + vector sampler + col-major GJ".into(),
    ];
    names.extend(timed.iter().map(|g| g.name.to_string()));
    let mut res: Vec<Vec<(f64, f64)>> = vec![Vec::new(); names.len()];
    let mut lv_names = Vec::new();
    let profile = std::env::var("E2E_PROFILE").map_or(true, |s| s != "0");
    let mut prof_out: Vec<String> = Vec::new();
    for &li in &levels {
        let params = LEVELS[li];
        let seed_k = seed96(1, li);
        let (pk, sk) = kem::keygen_deterministic(params, &seed_k);
        let fsk = F251Sk::new(params, &seed_k, &sk);
        let (gpk, gsk) = (impls[0].keygen)(params, &seed_k);
        let seed_e = seed96(2, li);
        let (ct, _) = kem::encaps_deterministic(&pk, &seed_e);
        let ct = ct.to_bytes();
        let (gct, _) = (impls[0].encaps)(&gpk, &seed_e);
        let lv = Level { params, pk, sk, fsk, gpk, gsk, seed_e, ct, gct };
        check(&lv, &impls, li);
        let real_ct = kem::Ciphertext::from_bytes(params, &lv.ct).unwrap();
        lv_names.push(format!("L{}", [1, 3, 5][li]));

        let mut fe: Vec<Box<dyn FnMut()>> = vec![
            Box::new(|| {
                let _ = std::hint::black_box(kem::encaps_deterministic(&lv.pk, &lv.seed_e));
            }),
            Box::new(|| {
                std::hint::black_box(f251_encaps(&lv.pk, &lv.seed_e, Sampler::Scalar));
            }),
            Box::new(|| {
                std::hint::black_box(f251_encaps(&lv.pk, &lv.seed_e, Sampler::Vector));
            }),
        ];
        for g in &timed {
            let (lvr, g) = (&lv, *g);
            fe.push(Box::new(move || {
                std::hint::black_box((g.encaps)(&lvr.gpk, &lvr.seed_e));
            }));
        }
        let mut fd: Vec<Box<dyn FnMut()>> = vec![
            Box::new(|| {
                let _ = std::hint::black_box(kem::decaps(&lv.sk, &real_ct));
            }),
            Box::new(|| {
                std::hint::black_box(f251_decaps(&lv.fsk, &lv.ct, Sampler::Scalar, Solver::Crate));
            }),
            Box::new(|| {
                std::hint::black_box(f251_decaps(&lv.fsk, &lv.ct, Sampler::Vector, Solver::Crate));
            }),
            Box::new(|| {
                std::hint::black_box(f251_decaps(&lv.fsk, &lv.ct, Sampler::Vector, Solver::ColMajor));
            }),
        ];
        for g in &timed {
            let (lvr, g) = (&lv, *g);
            fd.push(Box::new(move || {
                std::hint::black_box((g.decaps)(&lvr.gsk, &lvr.gct));
            }));
        }
        let te = time_rounds(rounds, &mut fe.iter_mut().map(|b| b.as_mut() as &mut dyn FnMut()).collect::<Vec<_>>());
        let td = time_rounds(rounds, &mut fd.iter_mut().map(|b| b.as_mut() as &mut dyn FnMut()).collect::<Vec<_>>());
        // encaps rows: real, scalar, vector, (col-major = vector), GF...
        let enc_map: Vec<usize> = (0..names.len()).map(|r| if r < 3 { r } else if r == 3 { 2 } else { r - 1 }).collect();
        for r in 0..names.len() {
            res[r].push(te[enc_map[r]]);
            res[r].push(td[r]);
        }
        if profile {
            prof_out.push(profile_level(&lv, &timed, (rounds / 2).max(3), lv_names.last().unwrap()));
        }
        println!("{} done (load average {})", lv_names.last().unwrap(), load_average());
    }

    println!("\nbest of {rounds} interleaved rounds, ms (median in parentheses)");
    print!("{:<40}", "");
    for l in &lv_names {
        print!(" | {:>18} {:>18}", format!("{l} encaps"), format!("{l} decaps"));
    }
    println!();
    for (r, name) in names.iter().enumerate() {
        print!("{name:<40}");
        for (i, &(best, med)) in res[r].iter().enumerate() {
            let sep = if i % 2 == 0 { " | " } else { " " };
            print!("{sep}{:>18}", format!("{best:.3} ({med:.3})"));
        }
        println!();
    }
    println!("\ncalibration, F251 skeleton (scalar sampler) / real crate, best times:");
    for (i, l) in lv_names.iter().enumerate() {
        println!(
            "  {l}: encaps {:.3}, decaps {:.3}",
            res[1][2 * i].0 / res[0][2 * i].0,
            res[1][2 * i + 1].0 / res[0][2 * i + 1].0
        );
    }
    println!("\nspeedup over the fair F251 baseline (vector sampler, crate GJ) | over F251 + col-major GJ, best times:");
    for (r, name) in names.iter().enumerate().skip(3) {
        let cells: Vec<String> = lv_names
            .iter()
            .enumerate()
            .map(|(i, l)| {
                format!(
                    "{l} enc {:.2}x dec {:.2}x | {:.2}x",
                    res[2][2 * i].0 / res[r][2 * i].0,
                    res[2][2 * i + 1].0 / res[r][2 * i + 1].0,
                    res[3][2 * i + 1].0 / res[r][2 * i + 1].0
                )
            })
            .collect();
        println!("  {name:<40} {}", cells.join("; "));
    }
    for p in &prof_out {
        print!("{p}");
    }
    println!("load average at end: {}", load_average());
}

/// Per-phase times of one level (best per phase over `rounds` calls; separate runs from the
/// table above, with the marks switched on).
fn profile_level(lv: &Level, timed: &[&GfImpl], rounds: usize, lname: &str) -> String {
    use std::fmt::Write;
    let best_of = |f: &mut dyn FnMut()| -> Vec<(&'static str, f64)> {
        let mut best: Vec<(&'static str, f64)> = Vec::new();
        for _ in 0..rounds {
            prof::take();
            f();
            for (name, t) in prof::take() {
                match best.iter_mut().find(|e| e.0 == name) {
                    Some(e) => e.1 = e.1.min(t),
                    None => best.push((name, t)),
                }
            }
        }
        best
    };
    prof::ON.store(true, std::sync::atomic::Ordering::Relaxed);
    let short = |g: &GfImpl| g.name.trim_start_matches("GF(2^8) ").to_string();
    let mut enc: Vec<(String, Vec<(&'static str, f64)>)> = vec![(
        "F251 baseline".into(),
        best_of(&mut || {
            std::hint::black_box(f251_encaps(&lv.pk, &lv.seed_e, Sampler::Vector));
        }),
    )];
    let mut dec: Vec<(String, Vec<(&'static str, f64)>)> = vec![
        (
            "F251 baseline".into(),
            best_of(&mut || {
                std::hint::black_box(f251_decaps(&lv.fsk, &lv.ct, Sampler::Vector, Solver::Crate));
            }),
        ),
        (
            "F251 col-major GJ".into(),
            best_of(&mut || {
                std::hint::black_box(f251_decaps(&lv.fsk, &lv.ct, Sampler::Vector, Solver::ColMajor));
            }),
        ),
    ];
    for g in timed {
        enc.push((
            short(g),
            best_of(&mut || {
                std::hint::black_box((g.encaps)(&lv.gpk, &lv.seed_e));
            }),
        ));
        dec.push((
            short(g),
            best_of(&mut || {
                std::hint::black_box((g.decaps)(&lv.gsk, &lv.gct));
            }),
        ));
    }
    prof::ON.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut out = String::new();
    for (what, cols) in [("encaps", &enc), ("decaps", &dec)] {
        let _ = writeln!(out, "\n{lname} {what} by phase, ms (best per phase over {rounds} calls):");
        let _ = write!(out, "  {:<26}", "phase");
        for (name, _) in cols.iter() {
            let _ = write!(out, " {:>24}", name);
        }
        let _ = writeln!(out);
        let mut phases: Vec<&'static str> = Vec::new();
        for (_, ph) in cols.iter() {
            for (n, _) in ph {
                if !phases.contains(n) {
                    phases.push(n);
                }
            }
        }
        for ph in phases.iter().chain(std::iter::once(&"sum")) {
            let _ = write!(out, "  {:<26}", ph);
            for (_, v) in cols.iter() {
                let t = if *ph == "sum" { Some(v.iter().map(|e| e.1).sum::<f64>()) } else { v.iter().find(|e| e.0 == *ph).map(|e| e.1) };
                let _ = write!(out, " {:>24}", t.map_or("-".into(), |t| format!("{t:.3}")));
            }
            let _ = writeln!(out);
        }
    }
    out
}

/// Gauss-Jordan rows of the kernel benchmark: the constant-time solve of the decaps system
/// (pivot search, normalization, 3n x (K+1)), the crate's row-major `ct_solve_unique` against
/// the column-major solver in both fields, and the fixed-schedule rows on padded rows.
pub fn solve_rows(rng: &mut crate::Rng, impls: &[GfImpl]) {
    println!("\n== Constant-time solve of the decaps system (pivot search, normalization; 3n x (K+1), one branch; ms) ==");
    println!("   F251 crate = decaps_core::ct_solve_unique (row-major, conditional row swaps, one");
    println!("   ct_row_elim per row and pivot). col-major = gf::solve_colmajor: one-hot pivot rows,");
    println!("   one prepared multiplier per (pivot, column) applied to a whole column of 3n rows.");
    for (li, p) in LEVELS.iter().enumerate() {
        let (m, k) = (3 * p.n, p.k);
        let mp = pad32(m);
        let a251: Vec<Fp> = (0..m * k).map(|_| Fp::new_checked(rng.f251())).collect();
        let x0: Vec<Fp> = (0..k).map(|_| Fp::new_checked(rng.f251())).collect();
        let b251: Vec<Fp> = (0..m).map(|i| (0..k).fold(Fp::ZERO, |s, j| s + a251[i * k + j] * x0[j])).collect();
        let mut cm251 = vec![0u8; (k + 1) * mp];
        for i in 0..m {
            for j in 0..k {
                cm251[j * mp + i] = a251[i * k + j].value();
            }
            cm251[k * mp + i] = b251[i].value();
        }
        let a256: Vec<u8> = (0..m * k).map(|_| rng.byte()).collect();
        let x256: Vec<u8> = (0..k).map(|_| rng.byte()).collect();
        let mut cm256 = vec![0u8; (k + 1) * mp];
        for i in 0..m {
            let mut b = 0u8;
            for j in 0..k {
                cm256[j * mp + i] = a256[i * k + j];
                b ^= crate::gf_mul_ref(a256[i * k + j], x256[j]);
            }
            cm256[k * mp + i] = b;
        }
        let mut x = vec![Fp::ZERO; k];
        let mut work = vec![Fp::ZERO; (m + 1) * (k + 1)];
        let t_crate = crate::bench(
            || {
                std::hint::black_box(decaps_core::ct_solve_unique(&a251, &b251, m, k, &mut x, &mut work));
            },
            200.0,
        );
        assert_eq!(x, x0);
        let mut a = cm251.clone();
        let mut xb = vec![0u8; k];
        let t_cm = crate::bench(
            || {
                a.copy_from_slice(&cm251);
                std::hint::black_box(f251_solve_colmajor(&mut a, mp, m, k, &mut xb));
            },
            200.0,
        );
        assert!(xb.iter().zip(&x0).all(|(&g, w)| g == w.value()));
        let mut cells = vec![format!("F251 crate {:.3}", t_crate / 1e6), format!("F251 col-major {:.3}", t_cm / 1e6)];
        for g in impls.iter().filter(|g| g.timed) {
            let mut a = cm256.clone();
            let t = crate::bench(
                || {
                    a.copy_from_slice(&cm256);
                    std::hint::black_box((g.solve)(&mut a, mp, m, k, &mut xb));
                },
                200.0,
            );
            assert_eq!(xb, x256, "{} solve", g.name);
            cells.push(format!("{} col-major {:.3} ({:.2}x crate, {:.2}x F251 col-major)", g.name, t / 1e6, t_crate / t, t_cm / t));
        }
        println!("L{} {m} x {}: {}", [1, 3, 5][li], k + 1, cells.join(" | "));
    }
    println!("\n== Fixed-schedule Gauss-Jordan on padded rows (as the rows above, row length rounded up to 32");
    println!("   bytes, each row operation whole vectors from the block holding the pivot column; ms) ==");
    for (li, p) in LEVELS.iter().enumerate() {
        let (m, w, k) = (3 * p.n, p.k + 1, p.k);
        let wp = pad32(w);
        let base251: Vec<u8> = (0..m * wp).map(|i| if i % wp < w { rng.f251() } else { 0 }).collect();
        let base256: Vec<u8> = (0..m * wp).map(|i| if i % wp < w { rng.byte() } else { 0 }).collect();
        let mut a = base251.clone();
        let t251 = crate::bench(
            || {
                a.copy_from_slice(&base251);
                let mut piv = vec![Fp::ZERO; wp];
                for c in 0..k {
                    let c0 = c & !31;
                    piv[c0..].copy_from_slice(as_fp(&a[c * wp + c0..(c + 1) * wp]));
                    for i in 0..m {
                        if i != c {
                            let f = Fp::new_checked(a[i * wp + c]);
                            ct_row_elim(as_fp_mut(&mut a[i * wp + c0..(i + 1) * wp]), f, &piv[c0..]);
                        }
                    }
                }
                std::hint::black_box(&a);
            },
            200.0,
        );
        let mut cells = vec![format!("F251 ct_row_elim {:.3}", t251 / 1e6)];
        for g in impls.iter().filter(|g| g.timed) {
            let mut a = base256.clone();
            let t = crate::bench(|| (g.fixed_padded)(&mut a, &base256, m, wp, k), 200.0);
            cells.push(format!("{} {:.3} ({:.2}x)", g.name, t / 1e6, t251 / t));
        }
        println!("L{} {m} x {w} (stride {wp}): {}", [1, 3, 5][li], cells.join(" | "));
    }
}
