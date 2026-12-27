//! Parameter sets for BiVine-KEM v2 and BiVine-PKE v2 over F_251.
//!
//! All production parameter sets enforce:
//!   - Ratio r = n / o = 3 (completely eliminates Beullens' Intersection Attack),
//!   - K <= v = n - o = 2o (keeps rectangular MinRank L(x) 100% trivial; even K for 2-way SHAKE128),
//!   - Pure single-matrix ciphertext `ct = C ∈ F_251^{n x n}` (`ct_bytes = n * n`, zero `d` overhead),
//!   - Gap o - r_E = 24 / 32 / 40, so the dual-branch DFR is below 2^-398.6 / 2^-526.1 / 2^-653.7
//!     and the QROM decryption-failure term 4q*sqrt(DFR) at q = 2^64 queries is below
//!     2^-128 / 2^-192 / 2^-256 (see `paper/proofs/qrom_fo_and_s2d.md`),
//!   - 96-byte (768-bit) encapsulation seed `m`, 96-byte (768-bit) implicit-rejection secret
//!     `s_rej`, and 96-byte KeyGen seed (`pk_seed_in(32B) || sk_seed(64B)`, decoupling `pk_seed`
//!     from `sk_seed`), so every non-assumption QROM O2H term is <= 2^-319 << 2^-lambda at q = 2^64,
//!   - Cheapest attack (row-annihilator rank drop + Double-KKM Support Minors): at least
//!     133.8 / 196.6 / 261.6 bits PQ (140.7 / 204.1 / 269.5 bits std);
//!     ADWXXZ-25 Stacked-W_{Sbar} 1M BW >= 133.5 / 196.4 / 261.4 bits.

/// Byte length of the deterministic KeyGen master seed: `pk_seed_in (32B) || sk_seed (64B)`.
/// `pk_seed` is derived solely from the first 32 bytes, while secret material `(s_rej, S_L, S_R)`
/// is derived from the remaining 64 bytes (512 bits) salted with `pk_seed`.
pub const KEYGEN_SEED_BYTES: usize = 96;

/// Byte length of the encapsulation seed `m` (768 bits), keeping the QROM `G_0` seed-expansion
/// and guessing O2H terms below `2 * 2^64 * 2^-384 = 2^-319 << 2^-256` at `q = 2^64`.
pub const ENCAPS_SEED_BYTES: usize = 96;

/// Byte length of the implicit-rejection secret `s_rej` (768 bits), keeping the QROM implicit
/// rejection O2H term below `2 * 2^64 * 2^-384 = 2^-319 << 2^-256` at `q = 2^64`.
pub const REJ_SEED_BYTES: usize = 96;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Params {
    pub name: &'static str,
    pub id: u8,
    pub o: usize,
    pub n: usize,
    pub k: usize,
    pub r_e: usize,
}

impl Params {
    /// Toy parameter set strictly for fast unit/differential testing (NOT SECURE:
    /// ~30.6-bit Support-Minors security; broken end-to-end in ~12s on Apple Silicon
    /// by `cargo run --release --example high_bit_attacks`).
    pub const TOY: Self = Self {
        name: "BiVine-Toy",
        id: 0,
        o: 10,
        n: 30,
        k: 20,
        r_e: 6,
    };

    /// NIST Security Level 1 (465.5 KB PK, 33.8 KB CT, 133.8b annihilator + Double-KKM /
    /// 140.7b std PQ, DFR < 2^-398, KernQ = 171b, KS-Q = 268b, WedgeBip = 223.1b).
    pub const BIVINE_128: Self = Self {
        name: "BiVine-KEM-128",
        id: 1,
        o: 62,
        n: 186,
        k: 124,
        r_e: 38,
    };

    /// NIST Security Level 3 (1455.7 KB PK, 72.8 KB CT, 196.6b annihilator + Double-KKM /
    /// 204.1b std PQ, 196.4b ADWXXZ-25 1M BW, DFR < 2^-526, KernQ = 256b, KS-Q = 385b, WedgeBip = 285.8b).
    pub const BIVINE_192: Self = Self {
        name: "BiVine-KEM-192",
        id: 3,
        o: 91,
        n: 273,
        k: 180,
        r_e: 59,
    };

    /// NIST Security Level 5 (3375.0 KB PK, 126.6 KB CT, 261.6b annihilator + Double-KKM /
    /// 269.5b std PQ, DFR < 2^-653, KernQ = 341b, KS-Q = 502b, WedgeBip = 340.3b).
    pub const BIVINE_256: Self = Self {
        name: "BiVine-KEM-256",
        id: 5,
        o: 120,
        n: 360,
        k: 240,
        r_e: 80,
    };

    /// Validate structural invariants of a parameter set to prevent underflow/overflow
    /// (including `u32` accumulator bounds in `axpy_u32`, matching `bivine-inlean::paramsValidate`)
    /// or degenerate instances when deserializing untrusted inputs or creating masked keys.
    #[inline]
    pub const fn validate(&self) -> bool {
        let t = self.kernel_vecs_for_solve();
        if self.o < 1
            || self.n <= self.o
            || self.k < 1
            || self.r_e < 1
            || self.o < self.r_e + t
            || self.o > 1024
            || self.n > 4096
            || self.k > 4096
        {
            return false;
        }
        let v = self.n - self.o;
        // `k <= v`: decapsulation's kernel-recovery solve needs `K` unknowns against at most
        // `t*n` equations and recovers the message only when `K <= v`; larger `K` panicked
        // (out-of-bounds in `ct_solve_unique_nostd`) or silently failed. All standard sets
        // satisfy it (TOY: 20 <= 20, L1/L3/L5: K <= v).
        if v < 4 || self.k > v {
            return false;
        }
        // Guard against usize overflow in pk_bytes / ct_bytes / sk_bytes / masked_sk_bytes
        let Some(oo) = self.o.checked_mul(self.o) else { return false };
        let Some(koo) = self.k.checked_mul(oo) else { return false };
        let Some(pk) = koo.checked_add(33) else { return false };
        if self.n.checked_mul(self.n).is_none() {
            return false;
        }
        let Some(vo) = v.checked_mul(self.o) else { return false };
        let Some(vo6) = vo.checked_mul(6) else { return false };
        let Some(kv2) = v.checked_mul(8) else { return false };
        let Some(ko6) = self.o.checked_mul(24) else { return false };
        let Some(t1) = vo6.checked_add(1 + 3 * REJ_SEED_BYTES + 64) else { return false };
        let Some(t2) = t1.checked_add(kv2) else { return false };
        let Some(t3) = t2.checked_add(ko6) else { return false };
        t3.checked_add(pk).is_some()
    }

    #[inline]
    pub const fn v(&self) -> usize {
        self.n - self.o
    }

    #[inline]
    pub const fn pk_bytes(&self) -> usize {
        // 1B param id + 32B pk_seed + K * o * o bytes for R_0..R_{K-1}
        1 + 32 + self.k * self.o * self.o
    }

    #[inline]
    pub const fn ct_bytes(&self) -> usize {
        // Pure single-matrix ciphertext C ∈ F_251^{n x n} (zero auxiliary mask `d`!)
        self.n * self.n
    }

    #[inline]
    pub const fn sk_bytes(&self) -> usize {
        // 1B param id + v*o (S_L) + v*o (S_R) + REJ_SEED_BYTES (s_rej) + pk_bytes
        1 + 2 * self.v() * self.o + REJ_SEED_BYTES + self.pk_bytes()
    }

    #[inline]
    pub const fn masked_sk_bytes(&self) -> usize {
        // 3-share 2nd-order (2-SNI) MaskedSecretKey layout:
        // 1B param id + 6*(v*o) (s_l0..2, s_r0..2) + 3*REJ_SEED_BYTES (s_rej0..2)
        // + 2*(4*v) (mac_a_l, mac_a_r) + 6*(4*o) (mac_t_l0..2, mac_t_r0..2)
        // + 32B (mac_a_commit) + 32B (s_rej_commit) + pk_bytes
        let k_mac = 4;
        1 + 6 * self.v() * self.o
            + 3 * REJ_SEED_BYTES
            + 2 * k_mac * self.v()
            + 6 * k_mac * self.o
            + 32
            + 32
            + self.pk_bytes()
    }

    /// Number of kernel vectors used to build the overdetermined linear system for `r`.
    /// Each kernel vector yields `v = n - o = K` independent equations on `K` unknowns,
    /// so 3 vectors yield `3 * K` independent equations (rank-deficiency prob < 251^{-2K}).
    #[inline]
    pub const fn kernel_vecs_for_solve(&self) -> usize {
        3
    }
}
