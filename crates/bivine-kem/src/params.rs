//! Parameter sets for BiVine-KEM and BiVine-PKE over GF(2^8).
//!
//! All production sets satisfy:
//!   - `n = 3o` (Beullens' intersection attack needs `n < 3o`),
//!   - `K <= v = n - o` (one-vector rectangular MinRank on `L(x)` is trivial). `K` may be odd:
//!     the 4-way SHAKE128 loops handle any tail one lane at a time,
//!   - ciphertext `C` in `GF(2^8)^{n x n}` (`ct_bytes = n * n`),
//!   - the design rule of SPEC.md, Section 2.3:
//!       * dual-branch DFR <= 2^-(lambda + 64), so the decryption-failure term of the
//!         classical-ROM FO bound is below 2^-lambda for up to 2^64 random-oracle queries
//!         (L1/L3/L5: 2^-207 / 2^-271 / 2^-335, gap `o - r_E` = 12 / 16 / 20);
//!       * the cheapest known attack is at least lambda + 10 bits: Double-KKM Support Minors
//!         or the row-annihilator rank drop at the Krylov limit `(r+1) M^2`, or any other
//!         modeled attack if cheaper (`analysis/security_estimator.py`; L1/L3/L5: 138.4 /
//!         202.1 / 266.7 bits),
//!   - 96-byte encapsulation seed, implicit-rejection secret and KeyGen seed
//!     (`pk_seed_in (32B) || sk_seed (64B)`).
//!
//! The security claim rests on the Dec-BipSS / bipartite MinRank assumptions of the paper,
//! which are new; the margin above is relative to the attacks we know how to cost.

/// Byte length of the deterministic KeyGen master seed: `pk_seed_in (32B) || sk_seed (64B)`.
/// `pk_seed` is derived solely from the first 32 bytes, while secret material `(s_rej, S_L, S_R)`
/// is derived from the remaining 64 bytes (512 bits) salted with `pk_seed`.
pub const KEYGEN_SEED_BYTES: usize = 96;

/// Byte length of the encapsulation seed `m` (768 bits).
pub const ENCAPS_SEED_BYTES: usize = 96;

/// Byte length of the implicit-rejection secret `s_rej` (768 bits).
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

    /// NIST Security Level 1: 266.7 KB PK, 23.8 KB CT, DFR <= 2^-207, design-rule floor
    /// 138.4 bits (Double-KKM Support Minors, Krylov limit).
    pub const BIVINE_128: Self = Self {
        name: "BiVine-KEM-128",
        id: 1,
        o: 52,
        n: 156,
        k: 101,
        r_e: 40,
    };

    /// NIST Security Level 3: 857.4 KB PK, 50.8 KB CT, DFR <= 2^-271, design-rule floor
    /// 202.1 bits (Double-KKM Support Minors, Krylov limit).
    pub const BIVINE_192: Self = Self {
        name: "BiVine-KEM-192",
        id: 3,
        o: 76,
        n: 228,
        k: 152,
        r_e: 60,
    };

    /// NIST Security Level 5: 2052.4 KB PK, 91.4 KB CT, DFR <= 2^-335, design-rule floor
    /// 266.7 bits (Double-KKM Support Minors, Krylov limit).
    pub const BIVINE_256: Self = Self {
        name: "BiVine-KEM-256",
        id: 5,
        o: 102,
        n: 306,
        k: 202,
        r_e: 82,
    };

    /// Validate structural invariants of a parameter set to prevent underflow/overflow
    /// (including `K <= 254`, which the constant-time solver's one-byte row labels need) or
    /// degenerate instances when deserializing untrusted inputs or creating masked keys.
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
            || self.k > 254
        {
            return false;
        }
        let v = self.n - self.o;
        // `k <= v`: decapsulation's kernel-recovery solve needs `K` unknowns against at most
        // `t*n` equations and recovers the message only when `K <= v`. All standard sets
        // satisfy it (TOY: 20 <= 20, L1/L3/L5: 101 <= 104, 152 <= 152, 202 <= 204).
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
        // Pure single-matrix ciphertext C ∈ GF(2^8)^{n x n} (zero auxiliary mask `d`!)
        self.n * self.n
    }

    /// Serialized secret key: `id (1B) || KeyGen seed (96B)`. The key is re-derived from the seed.
    #[inline]
    pub const fn sk_bytes(&self) -> usize {
        1 + KEYGEN_SEED_BYTES
    }

    /// In-RAM expanded secret key of the bare-metal API (not a wire format):
    /// `id (1B) || S_L (v*o) || S_R (v*o) || s_rej (96B) || pk_bytes`.
    #[inline]
    pub const fn expanded_sk_bytes(&self) -> usize {
        1 + 2 * self.v() * self.o + REJ_SEED_BYTES + self.pk_bytes()
    }

    #[inline]
    pub const fn masked_sk_bytes(&self) -> usize {
        // 3-share MaskedSecretKey layout (other share counts:
        // masked::masked_sk_bytes_with_shares):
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
    /// so 3 vectors yield `3 * K` independent equations (rank-deficiency prob < 256^{-2K}).
    #[inline]
    pub const fn kernel_vecs_for_solve(&self) -> usize {
        3
    }
}
