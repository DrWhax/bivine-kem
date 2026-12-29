//! Self-contained FIPS-202 SHAKE128 & SHAKE256 extendable-output functions (XOF).
//!
//! Zero external dependencies; bit-exact verified against standard NIST FIPS-202
//! test vectors and Python `hashlib.shake_128` / `hashlib.shake_256`.
//!
//! Uses `SHAKE128` (rate 168 bytes) for public matrix expansion (`BiVine2-PUB`, matching
//! NIST FIPS 203 ML-KEM) and `SHAKE256` (rate 136 bytes) for all secret derivations and FO hashes.

use crate::field::{Fp, zeroize_bytes, zeroize_u64};

const RATE_BYTES: usize = 136; // SHAKE256 rate = 1088 bits = 136 bytes
const RATE_WORDS: usize = RATE_BYTES / 8; // 17 lanes
const RATE128_BYTES: usize = 168; // SHAKE128 rate = 1344 bits = 168 bytes
const RATE128_WORDS: usize = RATE128_BYTES / 8; // 21 lanes

const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

#[inline(never)]
fn keccak_f1600(s: &mut [u64; 25]) {
    let mut a = *s;
    for &rc in &RC {
        // Theta
        let c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
        let c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
        let c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
        let c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
        let c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];

        let d0 = c4 ^ c1.rotate_left(1);
        let d1 = c0 ^ c2.rotate_left(1);
        let d2 = c1 ^ c3.rotate_left(1);
        let d3 = c2 ^ c4.rotate_left(1);
        let d4 = c3 ^ c0.rotate_left(1);

        // Theta XOR + Rho + Pi (fully unrolled, zero serial dependency chain)
        let b0 = a[0] ^ d0;
        let b10 = (a[1] ^ d1).rotate_left(1);
        let b20 = (a[2] ^ d2).rotate_left(62);
        let b5 = (a[3] ^ d3).rotate_left(28);
        let b15 = (a[4] ^ d4).rotate_left(27);

        let b16 = (a[5] ^ d0).rotate_left(36);
        let b1 = (a[6] ^ d1).rotate_left(44);
        let b11 = (a[7] ^ d2).rotate_left(6);
        let b21 = (a[8] ^ d3).rotate_left(55);
        let b6 = (a[9] ^ d4).rotate_left(20);

        let b7 = (a[10] ^ d0).rotate_left(3);
        let b17 = (a[11] ^ d1).rotate_left(10);
        let b2 = (a[12] ^ d2).rotate_left(43);
        let b12 = (a[13] ^ d3).rotate_left(25);
        let b22 = (a[14] ^ d4).rotate_left(39);

        let b23 = (a[15] ^ d0).rotate_left(41);
        let b8 = (a[16] ^ d1).rotate_left(45);
        let b18 = (a[17] ^ d2).rotate_left(15);
        let b3 = (a[18] ^ d3).rotate_left(21);
        let b13 = (a[19] ^ d4).rotate_left(8);

        let b14 = (a[20] ^ d0).rotate_left(18);
        let b24 = (a[21] ^ d1).rotate_left(2);
        let b9 = (a[22] ^ d2).rotate_left(61);
        let b19 = (a[23] ^ d3).rotate_left(56);
        let b4 = (a[24] ^ d4).rotate_left(14);

        // Chi + Iota
        a[0] = b0 ^ ((!b1) & b2) ^ rc;
        a[1] = b1 ^ ((!b2) & b3);
        a[2] = b2 ^ ((!b3) & b4);
        a[3] = b3 ^ ((!b4) & b0);
        a[4] = b4 ^ ((!b0) & b1);

        a[5] = b5 ^ ((!b6) & b7);
        a[6] = b6 ^ ((!b7) & b8);
        a[7] = b7 ^ ((!b8) & b9);
        a[8] = b8 ^ ((!b9) & b5);
        a[9] = b9 ^ ((!b5) & b6);

        a[10] = b10 ^ ((!b11) & b12);
        a[11] = b11 ^ ((!b12) & b13);
        a[12] = b12 ^ ((!b13) & b14);
        a[13] = b13 ^ ((!b14) & b10);
        a[14] = b14 ^ ((!b10) & b11);

        a[15] = b15 ^ ((!b16) & b17);
        a[16] = b16 ^ ((!b17) & b18);
        a[17] = b17 ^ ((!b18) & b19);
        a[18] = b18 ^ ((!b19) & b15);
        a[19] = b19 ^ ((!b15) & b16);

        a[20] = b20 ^ ((!b21) & b22);
        a[21] = b21 ^ ((!b22) & b23);
        a[22] = b22 ^ ((!b23) & b24);
        a[23] = b23 ^ ((!b24) & b20);
        a[24] = b24 ^ ((!b20) & b21);
    }
    *s = a;
    zeroize_u64(&mut a);
}

/// Streaming SHAKE256 sponge. Automatically zeroizes its internal Keccak state
/// and rate buffer on `Drop` so absorbed secret material never lingers on the stack.
#[derive(Clone)]
pub struct Shake256 {
    state: [u64; 25],
    buf: [u8; RATE_BYTES],
    pos: usize,
    squeezing: bool,
}

impl Drop for Shake256 {
    fn drop(&mut self) {
        zeroize_u64(&mut self.state);
        zeroize_bytes(&mut self.buf);
    }
}

impl Default for Shake256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Shake256 {
    pub fn new() -> Self {
        Self {
            state: [0u64; 25],
            buf: [0u8; RATE_BYTES],
            pos: 0,
            squeezing: false,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        assert!(!self.squeezing, "cannot absorb after squeezing");
        while !data.is_empty() {
            let take = core::cmp::min(RATE_BYTES - self.pos, data.len());
            self.buf[self.pos..self.pos + take].copy_from_slice(&data[..take]);
            self.pos += take;
            data = &data[take..];
            if self.pos == RATE_BYTES {
                self.absorb_block();
                self.pos = 0;
            }
        }
    }

    fn absorb_block(&mut self) {
        for i in 0..RATE_WORDS {
            let w = u64::from_le_bytes(self.buf[i * 8..(i + 1) * 8].try_into().unwrap());
            self.state[i] ^= w;
        }
        keccak_f1600(&mut self.state);
    }

    fn finalize_if_needed(&mut self) {
        if self.squeezing {
            return;
        }
        // FIPS-202 SHAKE domain separator 0x1F, final bit 0x80
        self.buf[self.pos..RATE_BYTES].fill(0);
        self.buf[self.pos] ^= 0x1F;
        self.buf[RATE_BYTES - 1] ^= 0x80;
        self.absorb_block();
        self.dump_state_to_buf();
        self.pos = 0;
        self.squeezing = true;
    }

    fn dump_state_to_buf(&mut self) {
        for i in 0..RATE_WORDS {
            self.buf[i * 8..(i + 1) * 8].copy_from_slice(&self.state[i].to_le_bytes());
        }
    }

    pub fn squeeze(&mut self, mut out: &mut [u8]) {
        self.finalize_if_needed();
        while !out.is_empty() {
            if self.pos == RATE_BYTES {
                keccak_f1600(&mut self.state);
                self.dump_state_to_buf();
                self.pos = 0;
            }
            let take = core::cmp::min(RATE_BYTES - self.pos, out.len());
            out[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            out = &mut out[take..];
        }
    }

    pub fn squeeze_32(&mut self) -> [u8; 32] {
        let mut out = [0u8; 32];
        self.squeeze(&mut out);
        out
    }

    pub fn squeeze_96(&mut self) -> [u8; 96] {
        let mut out = [0u8; 96];
        self.squeeze(&mut out);
        out
    }

    /// Sample `count` uniformly random elements of F_251 via rejection sampling
    /// on bytes `< 251` (exact uniform distribution; acceptance probability 251/256 = 98.05%).
    /// Used for PUBLIC matrix expansion (`L_i, P_i, Q_i`).
    pub fn squeeze_fp_public(&mut self, out: &mut [Fp]) {
        let mut filled = 0;
        let mut chunk = [0u8; 256];
        while filled < out.len() {
            let need = out.len() - filled;
            let req = core::cmp::min(chunk.len(), need + (need >> 4) + 16);
            self.squeeze(&mut chunk[..req]);
            for &b in &chunk[..req] {
                if b < 251 {
                    out[filled] = Fp::new_checked(b);
                    filled += 1;
                    if filled == out.len() {
                        break;
                    }
                }
            }
        }
    }

    /// Constant-time near-uniform sampling of F_251 elements for SECRET data:
    /// draws a 64-bit word per element and reduces mod 251 in constant time
    /// (total variation distance < 251 / 2^64 < 2^{-56} per element, zero secret-dependent timing).
    pub fn squeeze_fp_secret_ct(&mut self, out: &mut [Fp]) {
        let mut buf = [0u8; 8];
        for slot in out.iter_mut() {
            self.squeeze(&mut buf);
            let w = u64::from_le_bytes(buf);
            *slot = Fp::from_u64(w);
        }
        zeroize_bytes(&mut buf);
    }
}

/// 2-way parallel SHAKE256 sponge (`Shake256x2`) computing two independent
/// SHAKE256 streams in lockstep. On `aarch64`, uses ARMv8.2-A hardware SHA3
/// instructions (`EOR3`, `RAX1`, `XAR`, `BCAX`) on `uint64x2_t` when available
/// (Apple Silicon M1-M5, Neoverse, etc.), with portable scalar fallback.
/// Uses a 2-block FIFO per lane so rejection-sampling phase drift between lanes
/// NEVER breaks 2-way hardware SHA3 lockstep! 100% bit-exact to two `Shake256`s.
pub struct Shake256x2 {
    st0: [u64; 25],
    st1: [u64; 25],
    buf0: [u8; 2 * RATE_BYTES],
    buf1: [u8; 2 * RATE_BYTES],
    head0: usize,
    len0: usize,
    head1: usize,
    len1: usize,
}

impl Drop for Shake256x2 {
    fn drop(&mut self) {
        zeroize_u64(&mut self.st0);
        zeroize_u64(&mut self.st1);
        zeroize_bytes(&mut self.buf0);
        zeroize_bytes(&mut self.buf1);
    }
}

// Reachable only with runtime detection (std) or a compile-time sha3 baseline: on generic
// aarch64-linux without std it would be dead code.
#[cfg(all(target_arch = "aarch64", any(feature = "std", target_feature = "sha3")))]
#[target_feature(enable = "sha3")]
unsafe fn keccak_f1600x2_sha3(s0: &mut [u64; 25], s1: &mut [u64; 25]) {
    use core::arch::aarch64::*;
    let mut a: [uint64x2_t; 25] = [vdupq_n_u64(0); 25];
    for i in 0..25 {
        a[i] = vcombine_u64(vcreate_u64(s0[i]), vcreate_u64(s1[i]));
    }

    for &rc in &RC {
        // Theta (2x EOR3 per column + RAX1 per lane)
        let c0 = veor3q_u64(veor3q_u64(a[0], a[5], a[10]), a[15], a[20]);
        let c1 = veor3q_u64(veor3q_u64(a[1], a[6], a[11]), a[16], a[21]);
        let c2 = veor3q_u64(veor3q_u64(a[2], a[7], a[12]), a[17], a[22]);
        let c3 = veor3q_u64(veor3q_u64(a[3], a[8], a[13]), a[18], a[23]);
        let c4 = veor3q_u64(veor3q_u64(a[4], a[9], a[14]), a[19], a[24]);

        let d0 = vrax1q_u64(c4, c1);
        let d1 = vrax1q_u64(c0, c2);
        let d2 = vrax1q_u64(c1, c3);
        let d3 = vrax1q_u64(c2, c4);
        let d4 = vrax1q_u64(c3, c0);

        // Theta-XOR + Rho + Pi (1x XAR per lane; rotr(64 - rotl))
        let b0 = veorq_u64(a[0], d0);
        let b10 = vxarq_u64::<63>(a[1], d1);
        let b20 = vxarq_u64::<2>(a[2], d2);
        let b5 = vxarq_u64::<36>(a[3], d3);
        let b15 = vxarq_u64::<37>(a[4], d4);

        let b16 = vxarq_u64::<28>(a[5], d0);
        let b1 = vxarq_u64::<20>(a[6], d1);
        let b11 = vxarq_u64::<58>(a[7], d2);
        let b21 = vxarq_u64::<9>(a[8], d3);
        let b6 = vxarq_u64::<44>(a[9], d4);

        let b7 = vxarq_u64::<61>(a[10], d0);
        let b17 = vxarq_u64::<54>(a[11], d1);
        let b2 = vxarq_u64::<21>(a[12], d2);
        let b12 = vxarq_u64::<39>(a[13], d3);
        let b22 = vxarq_u64::<25>(a[14], d4);

        let b23 = vxarq_u64::<23>(a[15], d0);
        let b8 = vxarq_u64::<19>(a[16], d1);
        let b18 = vxarq_u64::<49>(a[17], d2);
        let b3 = vxarq_u64::<43>(a[18], d3);
        let b13 = vxarq_u64::<56>(a[19], d4);

        let b14 = vxarq_u64::<46>(a[20], d0);
        let b24 = vxarq_u64::<62>(a[21], d1);
        let b9 = vxarq_u64::<3>(a[22], d2);
        let b19 = vxarq_u64::<8>(a[23], d3);
        let b4 = vxarq_u64::<50>(a[24], d4);

        // Chi + Iota (1x BCAX per lane: b_x ^ (b_{x+2} & ~b_{x+1}))
        a[0] = veorq_u64(vbcaxq_u64(b0, b2, b1), vdupq_n_u64(rc));
        a[1] = vbcaxq_u64(b1, b3, b2);
        a[2] = vbcaxq_u64(b2, b4, b3);
        a[3] = vbcaxq_u64(b3, b0, b4);
        a[4] = vbcaxq_u64(b4, b1, b0);

        a[5] = vbcaxq_u64(b5, b7, b6);
        a[6] = vbcaxq_u64(b6, b8, b7);
        a[7] = vbcaxq_u64(b7, b9, b8);
        a[8] = vbcaxq_u64(b8, b5, b9);
        a[9] = vbcaxq_u64(b9, b6, b5);

        a[10] = vbcaxq_u64(b10, b12, b11);
        a[11] = vbcaxq_u64(b11, b13, b12);
        a[12] = vbcaxq_u64(b12, b14, b13);
        a[13] = vbcaxq_u64(b13, b10, b14);
        a[14] = vbcaxq_u64(b14, b11, b10);

        a[15] = vbcaxq_u64(b15, b17, b16);
        a[16] = vbcaxq_u64(b16, b18, b17);
        a[17] = vbcaxq_u64(b17, b19, b18);
        a[18] = vbcaxq_u64(b18, b15, b19);
        a[19] = vbcaxq_u64(b19, b16, b15);

        a[20] = vbcaxq_u64(b20, b22, b21);
        a[21] = vbcaxq_u64(b21, b23, b22);
        a[22] = vbcaxq_u64(b22, b24, b23);
        a[23] = vbcaxq_u64(b23, b20, b24);
        a[24] = vbcaxq_u64(b24, b21, b20);
    }

    for i in 0..25 {
        s0[i] = vgetq_lane_u64::<0>(a[i]);
        s1[i] = vgetq_lane_u64::<1>(a[i]);
        unsafe { core::ptr::write_volatile(&mut a[i], vdupq_n_u64(0)) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

#[inline]
fn keccak_f1600x2(s0: &mut [u64; 25], s1: &mut [u64; 25]) {
    #[cfg(all(target_arch = "aarch64", not(feature = "std"), target_feature = "sha3"))]
    {
        unsafe { keccak_f1600x2_sha3(s0, s1) };
    }
    #[cfg(not(all(target_arch = "aarch64", not(feature = "std"), target_feature = "sha3")))]
    {
        #[cfg(all(target_arch = "aarch64", feature = "std"))]
        if std::arch::is_aarch64_feature_detected!("sha3") {
            // SAFETY: runtime feature check confirmed ARMv8.2-A sha3 support.
            unsafe {
                keccak_f1600x2_sha3(s0, s1);
            }
            return;
        }
        keccak_f1600(s0);
        keccak_f1600(s1);
    }
}

/// True 4-way SIMD AVX2 `Keccak-f[1600]` permutation executing 4 independent 1600-bit
/// sponges simultaneously in `YMM` 256-bit vector registers (4 x u64 lanes).
#[cfg(all(target_arch = "x86_64", any(feature = "std", target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
unsafe fn keccak_f1600x4_avx2(s: &mut [[u64; 25]; 4]) {
    use core::arch::x86_64::{
        __m256i, _mm256_andnot_si256, _mm256_or_si256, _mm256_set_epi64x, _mm256_set1_epi64x,
        _mm256_slli_epi64, _mm256_srli_epi64, _mm256_storeu_si256, _mm256_xor_si256,
    };

    macro_rules! rol4 {
        ($x:expr, $n:literal) => {
            _mm256_or_si256(
                _mm256_slli_epi64::<$n>($x),
                _mm256_srli_epi64::<{ 64 - $n }>($x),
            )
        };
    }

    let mut a = [_mm256_set1_epi64x(0); 25];
    for i in 0..25 {
        a[i] = _mm256_set_epi64x(
            s[3][i] as i64,
            s[2][i] as i64,
            s[1][i] as i64,
            s[0][i] as i64,
        );
    }

    for &rc in &RC {
        // Theta
        let c0 = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_xor_si256(a[0], a[5]), _mm256_xor_si256(a[10], a[15])),
            a[20],
        );
        let c1 = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_xor_si256(a[1], a[6]), _mm256_xor_si256(a[11], a[16])),
            a[21],
        );
        let c2 = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_xor_si256(a[2], a[7]), _mm256_xor_si256(a[12], a[17])),
            a[22],
        );
        let c3 = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_xor_si256(a[3], a[8]), _mm256_xor_si256(a[13], a[18])),
            a[23],
        );
        let c4 = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_xor_si256(a[4], a[9]), _mm256_xor_si256(a[14], a[19])),
            a[24],
        );

        let d0 = _mm256_xor_si256(c4, rol4!(c1, 1));
        let d1 = _mm256_xor_si256(c0, rol4!(c2, 1));
        let d2 = _mm256_xor_si256(c1, rol4!(c3, 1));
        let d3 = _mm256_xor_si256(c2, rol4!(c4, 1));
        let d4 = _mm256_xor_si256(c3, rol4!(c0, 1));

        // Theta XOR + Rho + Pi
        let b0 = _mm256_xor_si256(a[0], d0);
        let b10 = rol4!(_mm256_xor_si256(a[1], d1), 1);
        let b20 = rol4!(_mm256_xor_si256(a[2], d2), 62);
        let b5 = rol4!(_mm256_xor_si256(a[3], d3), 28);
        let b15 = rol4!(_mm256_xor_si256(a[4], d4), 27);

        let b16 = rol4!(_mm256_xor_si256(a[5], d0), 36);
        let b1 = rol4!(_mm256_xor_si256(a[6], d1), 44);
        let b11 = rol4!(_mm256_xor_si256(a[7], d2), 6);
        let b21 = rol4!(_mm256_xor_si256(a[8], d3), 55);
        let b6 = rol4!(_mm256_xor_si256(a[9], d4), 20);

        let b7 = rol4!(_mm256_xor_si256(a[10], d0), 3);
        let b17 = rol4!(_mm256_xor_si256(a[11], d1), 10);
        let b2 = rol4!(_mm256_xor_si256(a[12], d2), 43);
        let b12 = rol4!(_mm256_xor_si256(a[13], d3), 25);
        let b22 = rol4!(_mm256_xor_si256(a[14], d4), 39);

        let b23 = rol4!(_mm256_xor_si256(a[15], d0), 41);
        let b8 = rol4!(_mm256_xor_si256(a[16], d1), 45);
        let b18 = rol4!(_mm256_xor_si256(a[17], d2), 15);
        let b3 = rol4!(_mm256_xor_si256(a[18], d3), 21);
        let b13 = rol4!(_mm256_xor_si256(a[19], d4), 8);

        let b14 = rol4!(_mm256_xor_si256(a[20], d0), 18);
        let b24 = rol4!(_mm256_xor_si256(a[21], d1), 2);
        let b9 = rol4!(_mm256_xor_si256(a[22], d2), 61);
        let b19 = rol4!(_mm256_xor_si256(a[23], d3), 56);
        let b4 = rol4!(_mm256_xor_si256(a[24], d4), 14);

        // Chi + Iota
        let vrc = _mm256_set1_epi64x(rc as i64);
        a[0] = _mm256_xor_si256(_mm256_xor_si256(b0, _mm256_andnot_si256(b1, b2)), vrc);
        a[1] = _mm256_xor_si256(b1, _mm256_andnot_si256(b2, b3));
        a[2] = _mm256_xor_si256(b2, _mm256_andnot_si256(b3, b4));
        a[3] = _mm256_xor_si256(b3, _mm256_andnot_si256(b4, b0));
        a[4] = _mm256_xor_si256(b4, _mm256_andnot_si256(b0, b1));

        a[5] = _mm256_xor_si256(b5, _mm256_andnot_si256(b6, b7));
        a[6] = _mm256_xor_si256(b6, _mm256_andnot_si256(b7, b8));
        a[7] = _mm256_xor_si256(b7, _mm256_andnot_si256(b8, b9));
        a[8] = _mm256_xor_si256(b8, _mm256_andnot_si256(b9, b5));
        a[9] = _mm256_xor_si256(b9, _mm256_andnot_si256(b5, b6));

        a[10] = _mm256_xor_si256(b10, _mm256_andnot_si256(b11, b12));
        a[11] = _mm256_xor_si256(b11, _mm256_andnot_si256(b12, b13));
        a[12] = _mm256_xor_si256(b12, _mm256_andnot_si256(b13, b14));
        a[13] = _mm256_xor_si256(b13, _mm256_andnot_si256(b14, b10));
        a[14] = _mm256_xor_si256(b14, _mm256_andnot_si256(b10, b11));

        a[15] = _mm256_xor_si256(b15, _mm256_andnot_si256(b16, b17));
        a[16] = _mm256_xor_si256(b16, _mm256_andnot_si256(b17, b18));
        a[17] = _mm256_xor_si256(b17, _mm256_andnot_si256(b18, b19));
        a[18] = _mm256_xor_si256(b18, _mm256_andnot_si256(b19, b15));
        a[19] = _mm256_xor_si256(b19, _mm256_andnot_si256(b15, b16));

        a[20] = _mm256_xor_si256(b20, _mm256_andnot_si256(b21, b22));
        a[21] = _mm256_xor_si256(b21, _mm256_andnot_si256(b22, b23));
        a[22] = _mm256_xor_si256(b22, _mm256_andnot_si256(b23, b24));
        a[23] = _mm256_xor_si256(b23, _mm256_andnot_si256(b24, b20));
        a[24] = _mm256_xor_si256(b24, _mm256_andnot_si256(b20, b21));
    }

    let mut tmp = [0u64; 4];
    for i in 0..25 {
        // SAFETY: `tmp` is a valid 32-byte aligned/unaligned stack buffer for `_mm256_storeu_si256`.
        unsafe {
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, a[i]);
            core::ptr::write_volatile(&mut a[i], _mm256_set1_epi64x(0));
        }
        s[0][i] = tmp[0];
        s[1][i] = tmp[1];
        s[2][i] = tmp[2];
        s[3][i] = tmp[3];
    }
    zeroize_u64(&mut tmp);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

#[inline]
fn keccak_f1600x4(s: &mut [[u64; 25]; 4]) {
    #[cfg(all(target_arch = "x86_64", not(feature = "std"), target_feature = "avx2"))]
    {
        unsafe { keccak_f1600x4_avx2(s) };
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "std"), target_feature = "avx2")))]
    {
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                keccak_f1600x4_avx2(s);
            }
            return;
        }
        let (lo, hi) = s.split_at_mut(2);
        let (s0, s1) = lo.split_at_mut(1);
        let (s2, s3) = hi.split_at_mut(1);
        keccak_f1600x2(&mut s0[0], &mut s1[0]);
        keccak_f1600x2(&mut s2[0], &mut s3[0]);
    }
}

impl Shake256x2 {
    /// Initialize two independent SHAKE256 streams with equal-length inputs (< 136 bytes)
    /// and finalize both sponges into squeezing mode in a single 2-way permutation.
    pub fn new_absorbed_short(in0: &[u8], in1: &[u8]) -> Self {
        assert!(
            in0.len() < RATE_BYTES && in1.len() < RATE_BYTES,
            "Shake256x2::new_absorbed_short requires inputs strictly shorter than RATE_BYTES (136)"
        );
        let mut st0 = [0u64; 25];
        let mut st1 = [0u64; 25];
        let mut buf0 = [0u8; 2 * RATE_BYTES];
        let mut buf1 = [0u8; 2 * RATE_BYTES];

        buf0[..in0.len()].copy_from_slice(in0);
        buf0[in0.len()] ^= 0x1F;
        buf0[RATE_BYTES - 1] ^= 0x80;

        buf1[..in1.len()].copy_from_slice(in1);
        buf1[in1.len()] ^= 0x1F;
        buf1[RATE_BYTES - 1] ^= 0x80;

        for i in 0..RATE_WORDS {
            st0[i] ^= u64::from_le_bytes(buf0[i * 8..(i + 1) * 8].try_into().unwrap());
            st1[i] ^= u64::from_le_bytes(buf1[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        keccak_f1600x2(&mut st0, &mut st1);
        for i in 0..RATE_WORDS {
            buf0[i * 8..(i + 1) * 8].copy_from_slice(&st0[i].to_le_bytes());
            buf1[i * 8..(i + 1) * 8].copy_from_slice(&st1[i].to_le_bytes());
        }
        Self {
            st0,
            st1,
            buf0,
            buf1,
            head0: 0,
            len0: RATE_BYTES,
            head1: 0,
            len1: RATE_BYTES,
        }
    }

    #[inline]
    fn refill_both(&mut self) {
        // Compact remaining unread bytes to front of each 2*RATE_BYTES buffer
        if self.head0 > 0 {
            self.buf0.copy_within(self.head0..self.head0 + self.len0, 0);
            self.head0 = 0;
        }
        if self.head1 > 0 {
            self.buf1.copy_within(self.head1..self.head1 + self.len1, 0);
            self.head1 = 0;
        }
        debug_assert!(self.len0 <= RATE_BYTES && self.len1 <= RATE_BYTES);
        keccak_f1600x2(&mut self.st0, &mut self.st1);
        let w0 = self.len0;
        let w1 = self.len1;
        for i in 0..RATE_WORDS {
            self.buf0[w0 + i * 8..w0 + (i + 1) * 8].copy_from_slice(&self.st0[i].to_le_bytes());
            self.buf1[w1 + i * 8..w1 + (i + 1) * 8].copy_from_slice(&self.st1[i].to_le_bytes());
        }
        self.len0 += RATE_BYTES;
        self.len1 += RATE_BYTES;
    }

    #[inline]
    fn squeeze_lane0(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.len0 == 0 {
                keccak_f1600(&mut self.st0);
                for i in 0..RATE_WORDS {
                    self.buf0[i * 8..(i + 1) * 8].copy_from_slice(&self.st0[i].to_le_bytes());
                }
                self.head0 = 0;
                self.len0 = RATE_BYTES;
            }
            let take = core::cmp::min(self.len0, out.len());
            out[..take].copy_from_slice(&self.buf0[self.head0..self.head0 + take]);
            self.head0 += take;
            self.len0 -= take;
            out = &mut out[take..];
        }
    }

    #[inline]
    fn squeeze_lane1(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.len1 == 0 {
                keccak_f1600(&mut self.st1);
                for i in 0..RATE_WORDS {
                    self.buf1[i * 8..(i + 1) * 8].copy_from_slice(&self.st1[i].to_le_bytes());
                }
                self.head1 = 0;
                self.len1 = RATE_BYTES;
            }
            let take = core::cmp::min(self.len1, out.len());
            out[..take].copy_from_slice(&self.buf1[self.head1..self.head1 + take]);
            self.head1 += take;
            self.len1 -= take;
            out = &mut out[take..];
        }
    }

    /// Squeeze bytes from BOTH lanes using 2-way `keccak_f1600x2` whenever BOTH
    /// buffers have space for a new 136-byte block — immune to phase drift!
    pub fn squeeze_both(&mut self, mut out0: &mut [u8], mut out1: &mut [u8]) {
        while !out0.is_empty() && !out1.is_empty() {
            if self.len0 <= RATE_BYTES && self.len1 <= RATE_BYTES && (self.len0 < out0.len() || self.len1 < out1.len()) {
                self.refill_both();
            } else if self.len0 == 0 {
                keccak_f1600(&mut self.st0);
                for i in 0..RATE_WORDS {
                    self.buf0[i * 8..(i + 1) * 8].copy_from_slice(&self.st0[i].to_le_bytes());
                }
                self.head0 = 0;
                self.len0 = RATE_BYTES;
            } else if self.len1 == 0 {
                keccak_f1600(&mut self.st1);
                for i in 0..RATE_WORDS {
                    self.buf1[i * 8..(i + 1) * 8].copy_from_slice(&self.st1[i].to_le_bytes());
                }
                self.head1 = 0;
                self.len1 = RATE_BYTES;
            }
            let t0 = core::cmp::min(self.len0, out0.len());
            out0[..t0].copy_from_slice(&self.buf0[self.head0..self.head0 + t0]);
            self.head0 += t0;
            self.len0 -= t0;
            out0 = &mut out0[t0..];

            let t1 = core::cmp::min(self.len1, out1.len());
            out1[..t1].copy_from_slice(&self.buf1[self.head1..self.head1 + t1]);
            self.head1 += t1;
            self.len1 -= t1;
            out1 = &mut out1[t1..];
        }
        if !out0.is_empty() {
            self.squeeze_lane0(out0);
        }
        if !out1.is_empty() {
            self.squeeze_lane1(out1);
        }
    }

    /// 2-way bit-exact public F_251 rejection sampling for two equal-length buffers.
    /// Produces the EXACT same byte-by-byte stream and Fp elements as calling
    /// `Shake256::squeeze_fp_public` independently on lane 0 and lane 1.
    pub fn squeeze_fp_public_both(&mut self, out0: &mut [Fp], out1: &mut [Fp]) {
        debug_assert_eq!(out0.len(), out1.len());
        let target = out0.len();
        let mut f0 = 0usize;
        let mut f1 = 0usize;
        let mut c0 = [0u8; 256];
        let mut c1 = [0u8; 256];

        while f0 < target && f1 < target {
            let need0 = target - f0;
            let need1 = target - f1;
            let req0 = core::cmp::min(c0.len(), need0 + (need0 >> 4) + 16);
            let req1 = core::cmp::min(c1.len(), need1 + (need1 >> 4) + 16);
            self.squeeze_both(&mut c0[..req0], &mut c1[..req1]);
            for &b in &c0[..req0] {
                if b < 251 {
                    out0[f0] = Fp::new_checked(b);
                    f0 += 1;
                    if f0 == target {
                        break;
                    }
                }
            }
            for &b in &c1[..req1] {
                if b < 251 {
                    out1[f1] = Fp::new_checked(b);
                    f1 += 1;
                    if f1 == target {
                        break;
                    }
                }
            }
        }
        while f0 < target {
            let need0 = target - f0;
            let req0 = core::cmp::min(c0.len(), need0 + (need0 >> 4) + 16);
            self.squeeze_lane0(&mut c0[..req0]);
            for &b in &c0[..req0] {
                if b < 251 {
                    out0[f0] = Fp::new_checked(b);
                    f0 += 1;
                    if f0 == target {
                        break;
                    }
                }
            }
        }
        while f1 < target {
            let need1 = target - f1;
            let req1 = core::cmp::min(c1.len(), need1 + (need1 >> 4) + 16);
            self.squeeze_lane1(&mut c1[..req1]);
            for &b in &c1[..req1] {
                if b < 251 {
                    out1[f1] = Fp::new_checked(b);
                    f1 += 1;
                    if f1 == target {
                        break;
                    }
                }
            }
        }
    }
}

/// Convenience one-shot SHAKE256 producing 32 bytes from domain tag + slices.
pub fn shake256_32(domain: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut xof = Shake256::new();
    xof.update(domain);
    for p in parts {
        xof.update(p);
    }
    xof.squeeze_32()
}

/// Convenience one-shot SHAKE256 producing 96 bytes (768 bits) from domain tag + slices.
pub fn shake256_96(domain: &[u8], parts: &[&[u8]]) -> [u8; 96] {
    let mut xof = Shake256::new();
    xof.update(domain);
    for p in parts {
        xof.update(p);
    }
    xof.squeeze_96()
}

/// Streaming FIPS-202 SHAKE128 sponge (rate = 168 bytes = 21 lanes; +23.5% throughput
/// over SHAKE256 for public unstructured matrix expansion). Zeroizes state on `Drop`.
#[derive(Clone)]
pub struct Shake128 {
    state: [u64; 25],
    buf: [u8; RATE128_BYTES],
    pos: usize,
    squeezing: bool,
}

impl Drop for Shake128 {
    fn drop(&mut self) {
        zeroize_u64(&mut self.state);
        zeroize_bytes(&mut self.buf);
    }
}

impl Default for Shake128 {
    fn default() -> Self {
        Self::new()
    }
}

impl Shake128 {
    pub fn new() -> Self {
        Self {
            state: [0u64; 25],
            buf: [0u8; RATE128_BYTES],
            pos: 0,
            squeezing: false,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        assert!(!self.squeezing, "cannot absorb after squeezing");
        while !data.is_empty() {
            let take = core::cmp::min(RATE128_BYTES - self.pos, data.len());
            self.buf[self.pos..self.pos + take].copy_from_slice(&data[..take]);
            self.pos += take;
            data = &data[take..];
            if self.pos == RATE128_BYTES {
                self.absorb_block();
                self.pos = 0;
            }
        }
    }

    fn absorb_block(&mut self) {
        for i in 0..RATE128_WORDS {
            let w = u64::from_le_bytes(self.buf[i * 8..(i + 1) * 8].try_into().unwrap());
            self.state[i] ^= w;
        }
        keccak_f1600(&mut self.state);
    }

    fn finalize_if_needed(&mut self) {
        if self.squeezing {
            return;
        }
        self.buf[self.pos..RATE128_BYTES].fill(0);
        self.buf[self.pos] ^= 0x1F;
        self.buf[RATE128_BYTES - 1] ^= 0x80;
        self.absorb_block();
        self.dump_state_to_buf();
        self.pos = 0;
        self.squeezing = true;
    }

    fn dump_state_to_buf(&mut self) {
        for i in 0..RATE128_WORDS {
            self.buf[i * 8..(i + 1) * 8].copy_from_slice(&self.state[i].to_le_bytes());
        }
    }

    pub fn squeeze(&mut self, mut out: &mut [u8]) {
        self.finalize_if_needed();
        while !out.is_empty() {
            if self.pos == RATE128_BYTES {
                keccak_f1600(&mut self.state);
                self.dump_state_to_buf();
                self.pos = 0;
            }
            let take = core::cmp::min(RATE128_BYTES - self.pos, out.len());
            out[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            out = &mut out[take..];
        }
    }

    pub fn squeeze_fp_public(&mut self, out: &mut [Fp]) {
        let mut filled = 0;
        let mut chunk = [0u8; 256];
        while filled < out.len() {
            let need = out.len() - filled;
            let req = core::cmp::min(chunk.len(), need + (need >> 4) + 16);
            self.squeeze(&mut chunk[..req]);
            for &b in &chunk[..req] {
                if b < 251 {
                    out[filled] = Fp::new_checked(b);
                    filled += 1;
                    if filled == out.len() {
                        break;
                    }
                }
            }
        }
    }
}

/// 2-way parallel FIPS-202 SHAKE128 sponge (`Shake128x2`, rate = 168 bytes) using
/// ARMv8.2-A hardware SHA3 (`EOR3`/`RAX1`/`XAR`/`BCAX`) on `aarch64`, with 2-block FIFO
/// lockstep immune to rejection-sampling drift. 100% bit-exact to two `Shake128`s.
pub struct Shake128x2 {
    st0: [u64; 25],
    st1: [u64; 25],
    buf0: [u8; 2 * RATE128_BYTES],
    buf1: [u8; 2 * RATE128_BYTES],
    head0: usize,
    len0: usize,
    head1: usize,
    len1: usize,
}

impl Drop for Shake128x2 {
    fn drop(&mut self) {
        zeroize_u64(&mut self.st0);
        zeroize_u64(&mut self.st1);
        zeroize_bytes(&mut self.buf0);
        zeroize_bytes(&mut self.buf1);
    }
}

impl Shake128x2 {
    pub fn new_absorbed_short(in0: &[u8], in1: &[u8]) -> Self {
        assert!(
            in0.len() < RATE128_BYTES && in1.len() < RATE128_BYTES,
            "Shake128x2::new_absorbed_short requires inputs < RATE128_BYTES (168)"
        );
        let mut st0 = [0u64; 25];
        let mut st1 = [0u64; 25];
        let mut buf0 = [0u8; 2 * RATE128_BYTES];
        let mut buf1 = [0u8; 2 * RATE128_BYTES];

        buf0[..in0.len()].copy_from_slice(in0);
        buf0[in0.len()] ^= 0x1F;
        buf0[RATE128_BYTES - 1] ^= 0x80;

        buf1[..in1.len()].copy_from_slice(in1);
        buf1[in1.len()] ^= 0x1F;
        buf1[RATE128_BYTES - 1] ^= 0x80;

        for i in 0..RATE128_WORDS {
            st0[i] ^= u64::from_le_bytes(buf0[i * 8..(i + 1) * 8].try_into().unwrap());
            st1[i] ^= u64::from_le_bytes(buf1[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        keccak_f1600x2(&mut st0, &mut st1);
        for i in 0..RATE128_WORDS {
            buf0[i * 8..(i + 1) * 8].copy_from_slice(&st0[i].to_le_bytes());
            buf1[i * 8..(i + 1) * 8].copy_from_slice(&st1[i].to_le_bytes());
        }
        Self {
            st0,
            st1,
            buf0,
            buf1,
            head0: 0,
            len0: RATE128_BYTES,
            head1: 0,
            len1: RATE128_BYTES,
        }
    }

    #[inline]
    fn refill_both(&mut self) {
        if self.head0 > 0 {
            self.buf0.copy_within(self.head0..self.head0 + self.len0, 0);
            self.head0 = 0;
        }
        if self.head1 > 0 {
            self.buf1.copy_within(self.head1..self.head1 + self.len1, 0);
            self.head1 = 0;
        }
        debug_assert!(self.len0 <= RATE128_BYTES && self.len1 <= RATE128_BYTES);
        keccak_f1600x2(&mut self.st0, &mut self.st1);
        let w0 = self.len0;
        let w1 = self.len1;
        for i in 0..RATE128_WORDS {
            self.buf0[w0 + i * 8..w0 + (i + 1) * 8].copy_from_slice(&self.st0[i].to_le_bytes());
            self.buf1[w1 + i * 8..w1 + (i + 1) * 8].copy_from_slice(&self.st1[i].to_le_bytes());
        }
        self.len0 += RATE128_BYTES;
        self.len1 += RATE128_BYTES;
    }

    #[inline]
    fn squeeze_lane0(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.len0 == 0 {
                keccak_f1600(&mut self.st0);
                for i in 0..RATE128_WORDS {
                    self.buf0[i * 8..(i + 1) * 8].copy_from_slice(&self.st0[i].to_le_bytes());
                }
                self.head0 = 0;
                self.len0 = RATE128_BYTES;
            }
            let take = core::cmp::min(self.len0, out.len());
            out[..take].copy_from_slice(&self.buf0[self.head0..self.head0 + take]);
            self.head0 += take;
            self.len0 -= take;
            out = &mut out[take..];
        }
    }

    #[inline]
    fn squeeze_lane1(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.len1 == 0 {
                keccak_f1600(&mut self.st1);
                for i in 0..RATE128_WORDS {
                    self.buf1[i * 8..(i + 1) * 8].copy_from_slice(&self.st1[i].to_le_bytes());
                }
                self.head1 = 0;
                self.len1 = RATE128_BYTES;
            }
            let take = core::cmp::min(self.len1, out.len());
            out[..take].copy_from_slice(&self.buf1[self.head1..self.head1 + take]);
            self.head1 += take;
            self.len1 -= take;
            out = &mut out[take..];
        }
    }

    pub fn squeeze_both(&mut self, mut out0: &mut [u8], mut out1: &mut [u8]) {
        while !out0.is_empty() && !out1.is_empty() {
            if self.len0 <= RATE128_BYTES
                && self.len1 <= RATE128_BYTES
                && (self.len0 < out0.len() || self.len1 < out1.len())
            {
                self.refill_both();
            } else if self.len0 == 0 {
                keccak_f1600(&mut self.st0);
                for i in 0..RATE128_WORDS {
                    self.buf0[i * 8..(i + 1) * 8].copy_from_slice(&self.st0[i].to_le_bytes());
                }
                self.head0 = 0;
                self.len0 = RATE128_BYTES;
            } else if self.len1 == 0 {
                keccak_f1600(&mut self.st1);
                for i in 0..RATE128_WORDS {
                    self.buf1[i * 8..(i + 1) * 8].copy_from_slice(&self.st1[i].to_le_bytes());
                }
                self.head1 = 0;
                self.len1 = RATE128_BYTES;
            }
            let t0 = core::cmp::min(self.len0, out0.len());
            out0[..t0].copy_from_slice(&self.buf0[self.head0..self.head0 + t0]);
            self.head0 += t0;
            self.len0 -= t0;
            out0 = &mut out0[t0..];

            let t1 = core::cmp::min(self.len1, out1.len());
            out1[..t1].copy_from_slice(&self.buf1[self.head1..self.head1 + t1]);
            self.head1 += t1;
            self.len1 -= t1;
            out1 = &mut out1[t1..];
        }
        if !out0.is_empty() {
            self.squeeze_lane0(out0);
        }
        if !out1.is_empty() {
            self.squeeze_lane1(out1);
        }
    }

    pub fn squeeze_fp_public_both(&mut self, out0: &mut [Fp], out1: &mut [Fp]) {
        debug_assert_eq!(out0.len(), out1.len());
        let target = out0.len();
        let mut f0 = 0usize;
        let mut f1 = 0usize;
        let mut c0 = [0u8; 256];
        let mut c1 = [0u8; 256];

        while f0 < target && f1 < target {
            let need0 = target - f0;
            let need1 = target - f1;
            let req0 = core::cmp::min(c0.len(), need0 + (need0 >> 4) + 16);
            let req1 = core::cmp::min(c1.len(), need1 + (need1 >> 4) + 16);
            self.squeeze_both(&mut c0[..req0], &mut c1[..req1]);
            for &b in &c0[..req0] {
                if b < 251 {
                    out0[f0] = Fp::new_checked(b);
                    f0 += 1;
                    if f0 == target {
                        break;
                    }
                }
            }
            for &b in &c1[..req1] {
                if b < 251 {
                    out1[f1] = Fp::new_checked(b);
                    f1 += 1;
                    if f1 == target {
                        break;
                    }
                }
            }
        }
        while f0 < target {
            let need0 = target - f0;
            let req0 = core::cmp::min(c0.len(), need0 + (need0 >> 4) + 16);
            self.squeeze_lane0(&mut c0[..req0]);
            for &b in &c0[..req0] {
                if b < 251 {
                    out0[f0] = Fp::new_checked(b);
                    f0 += 1;
                    if f0 == target {
                        break;
                    }
                }
            }
        }
        while f1 < target {
            let need1 = target - f1;
            let req1 = core::cmp::min(c1.len(), need1 + (need1 >> 4) + 16);
            self.squeeze_lane1(&mut c1[..req1]);
            for &b in &c1[..req1] {
                if b < 251 {
                    out1[f1] = Fp::new_checked(b);
                    f1 += 1;
                    if f1 == target {
                        break;
                    }
                }
            }
        }
    }
}

/// 4-way parallel FIPS-202 SHAKE128 sponge (rate 168 bytes per lane).
/// Uses true 4-lane AVX2 SIMD `Keccak-f[1600]` on `x86_64`, and 2x hardware ARMv8.2-A SHA3
/// (`keccak_f1600x2`) on `aarch64`. Zeroizes all 4 states and buffers on `Drop`.
pub struct Shake128x4 {
    st: [[u64; 25]; 4],
    buf: [[u8; 2 * RATE128_BYTES]; 4],
    head: [usize; 4],
    len: [usize; 4],
}

impl Drop for Shake128x4 {
    fn drop(&mut self) {
        for lane in 0..4 {
            zeroize_u64(&mut self.st[lane]);
            zeroize_bytes(&mut self.buf[lane]);
        }
    }
}

impl Shake128x4 {
    /// Initialize four independent SHAKE128 streams with inputs shorter than `RATE128_BYTES` (168)
    /// and finalize all four sponges in a single 4-way Keccak permutation.
    pub fn new_absorbed_short(inputs: [&[u8]; 4]) -> Self {
        let mut st = [[0u64; 25]; 4];
        let mut buf = [[0u8; 2 * RATE128_BYTES]; 4];
        for lane in 0..4 {
            let inp = inputs[lane];
            assert!(
                inp.len() < RATE128_BYTES,
                "Shake128x4::new_absorbed_short requires inputs < RATE128_BYTES (168)"
            );
            buf[lane][..inp.len()].copy_from_slice(inp);
            buf[lane][inp.len()] ^= 0x1F;
            buf[lane][RATE128_BYTES - 1] ^= 0x80;
            for i in 0..RATE128_WORDS {
                st[lane][i] ^=
                    u64::from_le_bytes(buf[lane][i * 8..(i + 1) * 8].try_into().unwrap());
            }
        }
        keccak_f1600x4(&mut st);
        for lane in 0..4 {
            for i in 0..RATE128_WORDS {
                buf[lane][i * 8..(i + 1) * 8].copy_from_slice(&st[lane][i].to_le_bytes());
            }
        }
        Self {
            st,
            buf,
            head: [0; 4],
            len: [RATE128_BYTES; 4],
        }
    }

    #[inline]
    fn refill_all(&mut self) {
        for lane in 0..4 {
            if self.head[lane] > 0 && self.len[lane] > 0 {
                self.buf[lane].copy_within(self.head[lane]..self.head[lane] + self.len[lane], 0);
            }
            self.head[lane] = 0;
        }
        keccak_f1600x4(&mut self.st);
        for lane in 0..4 {
            let w = self.len[lane];
            for i in 0..RATE128_WORDS {
                self.buf[lane][w + i * 8..w + (i + 1) * 8]
                    .copy_from_slice(&self.st[lane][i].to_le_bytes());
            }
            self.len[lane] += RATE128_BYTES;
        }
    }

    #[inline]
    fn squeeze_lane(&mut self, lane: usize, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.len[lane] == 0 {
                keccak_f1600(&mut self.st[lane]);
                for i in 0..RATE128_WORDS {
                    self.buf[lane][i * 8..(i + 1) * 8]
                        .copy_from_slice(&self.st[lane][i].to_le_bytes());
                }
                self.head[lane] = 0;
                self.len[lane] = RATE128_BYTES;
            }
            let take = core::cmp::min(self.len[lane], out.len());
            out[..take].copy_from_slice(&self.buf[lane][self.head[lane]..self.head[lane] + take]);
            self.head[lane] += take;
            self.len[lane] -= take;
            out = &mut out[take..];
        }
    }

    pub fn squeeze_4(&mut self, mut outs: [&mut [u8]; 4]) {
        while outs.iter().all(|o| !o.is_empty()) {
            let can_batch = self.len.iter().all(|&l| l <= RATE128_BYTES);
            let need_refill = (0..4).any(|l| self.len[l] < outs[l].len());
            if can_batch && need_refill {
                self.refill_all();
            } else {
                for lane in 0..4 {
                    if self.len[lane] == 0 {
                        keccak_f1600(&mut self.st[lane]);
                        for i in 0..RATE128_WORDS {
                            self.buf[lane][i * 8..(i + 1) * 8]
                                .copy_from_slice(&self.st[lane][i].to_le_bytes());
                        }
                        self.head[lane] = 0;
                        self.len[lane] = RATE128_BYTES;
                    }
                }
            }
            for lane in 0..4 {
                let take = core::cmp::min(self.len[lane], outs[lane].len());
                outs[lane][..take]
                    .copy_from_slice(&self.buf[lane][self.head[lane]..self.head[lane] + take]);
                self.head[lane] += take;
                self.len[lane] -= take;
                let rest = core::mem::take(&mut outs[lane]);
                outs[lane] = &mut rest[take..];
            }
        }
        for (lane, out) in outs.into_iter().enumerate() {
            if !out.is_empty() {
                self.squeeze_lane(lane, out);
            }
        }
    }

    pub fn squeeze_fp_public_4(&mut self, outs: [&mut [Fp]; 4]) {
        let target = outs[0].len();
        debug_assert!(outs.iter().all(|o| o.len() == target));
        let mut filled = [0usize; 4];
        let mut c0 = [0u8; 256];
        let mut c1 = [0u8; 256];
        let mut c2 = [0u8; 256];
        let mut c3 = [0u8; 256];

        while filled.iter().all(|&f| f < target) {
            let req = |f: usize| {
                let need = target - f;
                core::cmp::min(256, need + (need >> 4) + 16)
            };
            let r0 = req(filled[0]);
            let r1 = req(filled[1]);
            let r2 = req(filled[2]);
            let r3 = req(filled[3]);
            self.squeeze_4([&mut c0[..r0], &mut c1[..r1], &mut c2[..r2], &mut c3[..r3]]);
            let chunks: [&[u8]; 4] = [&c0[..r0], &c1[..r1], &c2[..r2], &c3[..r3]];
            for lane in 0..4 {
                for &b in chunks[lane] {
                    if b < 251 {
                        outs[lane][filled[lane]] = Fp::new_checked(b);
                        filled[lane] += 1;
                        if filled[lane] == target {
                            break;
                        }
                    }
                }
            }
        }
        for lane in 0..4 {
            while filled[lane] < target {
                let need = target - filled[lane];
                let r = core::cmp::min(256, need + (need >> 4) + 16);
                self.squeeze_lane(lane, &mut c0[..r]);
                for &b in &c0[..r] {
                    if b < 251 {
                        outs[lane][filled[lane]] = Fp::new_checked(b);
                        filled[lane] += 1;
                        if filled[lane] == target {
                            break;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn test_shake256_empty_nist_vector() {
        // Standard NIST FIPS-202 SHAKE256("", 32):
        // 46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f
        let mut xof = Shake256::new();
        let out = xof.squeeze_32();
        let expected: [u8; 32] = [
            0x46, 0xb9, 0xdd, 0x2b, 0x0b, 0xa8, 0x8d, 0x13,
            0x23, 0x3b, 0x3f, 0xeb, 0x74, 0x3e, 0xeb, 0x24,
            0x3f, 0xcd, 0x52, 0xea, 0x62, 0xb8, 0x1b, 0x82,
            0xb5, 0x0c, 0x27, 0x64, 0x6e, 0xd5, 0x76, 0x2f,
        ];
        assert_eq!(out, expected);
    }

    #[test]
    fn test_shake256_abc_vector() {
        // SHAKE256("abc", 32):
        // 483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739
        let mut xof = Shake256::new();
        xof.update(b"abc");
        let out = xof.squeeze_32();
        let expected: [u8; 32] = [
            0x48, 0x33, 0x66, 0x60, 0x13, 0x60, 0xa8, 0x77,
            0x1c, 0x68, 0x63, 0x08, 0x0c, 0xc4, 0x11, 0x4d,
            0x8d, 0xb4, 0x45, 0x30, 0xf8, 0xf1, 0xe1, 0xee,
            0x4f, 0x94, 0xea, 0x37, 0xe7, 0x8b, 0x57, 0x39,
        ];
        assert_eq!(out, expected);
    }

    #[test]
    fn test_shake256x2_bit_exact() {
        let in0 = b"BiVine-PUB\x010123456789abcdef0123456789abcdef\x00\x00\x00\x00";
        let in1 = b"BiVine-PUB\x010123456789abcdef0123456789abcdef\x01\x00\x00\x00";

        let mut s0 = Shake256::new();
        s0.update(in0);
        let mut s1 = Shake256::new();
        s1.update(in1);

        let mut x2 = Shake256x2::new_absorbed_short(in0, in1);

        // Verify raw multi-block squeeze bit-exactness
        let mut r0 = vec![0u8; 1024];
        let mut r1 = vec![0u8; 1024];
        s0.squeeze(&mut r0);
        s1.squeeze(&mut r1);
        let mut p0 = vec![0u8; 1024];
        let mut p1 = vec![0u8; 1024];
        x2.squeeze_both(&mut p0, &mut p1);
        assert_eq!(r0, p0);
        assert_eq!(r1, p1);

        // Verify F_251 public rejection sampling bit-exactness across 3 sequential blocks (L, P, Q)
        let mut l0_ref = vec![Fp::ZERO; 112 * 112];
        let mut l1_ref = vec![Fp::ZERO; 112 * 112];
        let mut p0_ref = vec![Fp::ZERO; 112 * 56];
        let mut p1_ref = vec![Fp::ZERO; 112 * 56];
        let mut q0_ref = vec![Fp::ZERO; 56 * 112];
        let mut q1_ref = vec![Fp::ZERO; 56 * 112];
        s0.squeeze_fp_public(&mut l0_ref);
        s0.squeeze_fp_public(&mut p0_ref);
        s0.squeeze_fp_public(&mut q0_ref);
        s1.squeeze_fp_public(&mut l1_ref);
        s1.squeeze_fp_public(&mut p1_ref);
        s1.squeeze_fp_public(&mut q1_ref);

        let mut l0_x2 = vec![Fp::ZERO; 112 * 112];
        let mut l1_x2 = vec![Fp::ZERO; 112 * 112];
        let mut p0_x2 = vec![Fp::ZERO; 112 * 56];
        let mut p1_x2 = vec![Fp::ZERO; 112 * 56];
        let mut q0_x2 = vec![Fp::ZERO; 56 * 112];
        let mut q1_x2 = vec![Fp::ZERO; 56 * 112];
        x2.squeeze_fp_public_both(&mut l0_x2, &mut l1_x2);
        x2.squeeze_fp_public_both(&mut p0_x2, &mut p1_x2);
        x2.squeeze_fp_public_both(&mut q0_x2, &mut q1_x2);

        assert_eq!(l0_ref, l0_x2);
        assert_eq!(l1_ref, l1_x2);
        assert_eq!(p0_ref, p0_x2);
        assert_eq!(p1_ref, p1_x2);
        assert_eq!(q0_ref, q0_x2);
        assert_eq!(q1_ref, q1_x2);
    }

    #[test]
    fn test_shake128_and_x2_nist_vectors() {
        // NIST FIPS-202 SHAKE128("", 32):
        // 7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26
        let mut s = Shake128::new();
        let mut out = [0u8; 32];
        s.squeeze(&mut out);
        let expected: [u8; 32] = [
            0x7f, 0x9c, 0x2b, 0xa4, 0xe8, 0x8f, 0x82, 0x7d,
            0x61, 0x60, 0x45, 0x50, 0x76, 0x05, 0x85, 0x3e,
            0xd7, 0x3b, 0x80, 0x93, 0xf6, 0xef, 0xbc, 0x88,
            0xeb, 0x1a, 0x6e, 0xac, 0xfa, 0x66, 0xef, 0x26,
        ];
        assert_eq!(out, expected);

        // Verify Shake128x2 bit-exactness against two independent Shake128s
        let in0 = b"BiVine2-PUB\x010123456789abcdef0123456789abcdef\x00\x00\x00\x00";
        let in1 = b"BiVine2-PUB\x010123456789abcdef0123456789abcdef\x01\x00\x00\x00";
        let mut s0 = Shake128::new();
        s0.update(in0);
        let mut s1 = Shake128::new();
        s1.update(in1);
        let mut x2 = Shake128x2::new_absorbed_short(in0, in1);

        let mut a0 = vec![Fp::ZERO; 92 * 92];
        let mut a1 = vec![Fp::ZERO; 92 * 92];
        let mut b0 = vec![Fp::ZERO; 92 * 92];
        let mut b1 = vec![Fp::ZERO; 92 * 92];
        s0.squeeze_fp_public(&mut a0);
        s1.squeeze_fp_public(&mut a1);
        x2.squeeze_fp_public_both(&mut b0, &mut b1);
        assert_eq!(a0, b0);
        assert_eq!(a1, b1);
    }

    #[test]
    fn test_shake128x4_bit_exact() {
        let in0 = b"BiVine2-PUB\x010123456789abcdef0123456789abcdef\x00\x00\x00\x00";
        let in1 = b"BiVine2-PUB\x010123456789abcdef0123456789abcdef\x01\x00\x00\x00";
        let in2 = b"BiVine2-PUB\x010123456789abcdef0123456789abcdef\x02\x00\x00\x00";
        let in3 = b"BiVine2-PUB\x010123456789abcdef0123456789abcdef\x03\x00\x00\x00";

        let mut s = [Shake128::new(), Shake128::new(), Shake128::new(), Shake128::new()];
        s[0].update(in0);
        s[1].update(in1);
        s[2].update(in2);
        s[3].update(in3);

        let mut x4 = Shake128x4::new_absorbed_short([in0, in1, in2, in3]);

        // Raw multi-block squeeze parity
        let mut r0 = vec![0u8; 700];
        let mut r1 = vec![0u8; 700];
        let mut r2 = vec![0u8; 700];
        let mut r3 = vec![0u8; 700];
        s[0].squeeze(&mut r0);
        s[1].squeeze(&mut r1);
        s[2].squeeze(&mut r2);
        s[3].squeeze(&mut r3);

        let mut p0 = vec![0u8; 700];
        let mut p1 = vec![0u8; 700];
        let mut p2 = vec![0u8; 700];
        let mut p3 = vec![0u8; 700];
        x4.squeeze_4([&mut p0, &mut p1, &mut p2, &mut p3]);
        assert_eq!(r0, p0);
        assert_eq!(r1, p1);
        assert_eq!(r2, p2);
        assert_eq!(r3, p3);

        // F_251 public rejection sampling parity
        let mut a0 = vec![Fp::ZERO; 92 * 92];
        let mut a1 = vec![Fp::ZERO; 92 * 92];
        let mut a2 = vec![Fp::ZERO; 92 * 92];
        let mut a3 = vec![Fp::ZERO; 92 * 92];
        s[0].squeeze_fp_public(&mut a0);
        s[1].squeeze_fp_public(&mut a1);
        s[2].squeeze_fp_public(&mut a2);
        s[3].squeeze_fp_public(&mut a3);

        let mut b0 = vec![Fp::ZERO; 92 * 92];
        let mut b1 = vec![Fp::ZERO; 92 * 92];
        let mut b2 = vec![Fp::ZERO; 92 * 92];
        let mut b3 = vec![Fp::ZERO; 92 * 92];
        x4.squeeze_fp_public_4([&mut b0, &mut b1, &mut b2, &mut b3]);
        assert_eq!(a0, b0);
        assert_eq!(a1, b1);
        assert_eq!(a2, b2);
        assert_eq!(a3, b3);
    }

    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    #[test]
    fn test_keccak_f1600x4_avx2_direct_parity() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut s_avx = [[0u64; 25]; 4];
        for lane in 0..4 {
            for i in 0..25 {
                s_avx[lane][i] = ((lane as u64 + 1) << 40) ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            }
        }
        let mut s_ref = s_avx;
        for lane in 0..4 {
            keccak_f1600(&mut s_ref[lane]);
        }
        // SAFETY: `is_x86_feature_detected!("avx2")` checked above.
        unsafe { keccak_f1600x4_avx2(&mut s_avx) };
        assert_eq!(s_avx, s_ref, "AVX2 4-way Keccak diverged from scalar reference!");
    }
}
