//! BiVine-Challenge: Open Post-Quantum Cryptanalytic Challenge Ladder (31 bits -> 270 bits PQ).
//!
//! Inspired by the Darmstadt LWE and Fukuoka MQ Challenge suites, this tool generates,
//! exports, and verifies a calibrated 11-tier ladder of unstructured Bipartite Oil-and-Vinegar
//! (`BipSS` key-recovery and `BiVine-KEM` ciphertext-recovery) challenges over F_251,
//! culminating in all three production targets (`BiVine-KEM-128`, `192`, and `256`).
//!
//! Every challenge uses `r = n / o = 3` and `K = v = 2o` (exact BiVine-KEM aspect ratio).
//!
//! Usage:
//!   cargo run --release --example challenge_ladder                         # generate challenges/manifest.txt
//!   cargo run --release --example challenge_ladder -- --verify-manifest    # bit-exact verify manifest
//!   cargo run --release --example challenge_ladder -- --export BiVine-Chal-31 ./out
//!   cargo run --release --example challenge_ladder -- --check-ss BiVine-Chal-31 <64-hex-ss>
//!   cargo run --release --example challenge_ladder -- --check-key BiVine-Chal-31 <ol.bin> <or.bin>

#![allow(clippy::needless_range_loop)]

use std::env;
use std::fs;
use std::path::Path;

use bivine_kem::field::Fp;
use bivine_kem::kem::{
    PublicKey, decaps, encaps_deterministic, expand_public_blocks, keygen_deterministic,
};
use bivine_kem::linalg::Matrix;
use bivine_kem::params::Params;
use bivine_kem::simd::{axpy_u32, dot_fp};
use bivine_kem::xof::{shake256_32, shake256_96};

#[derive(Copy, Clone)]
struct ChallengeTier {
    params: Params,
    pq_bits: &'static str,
    sm_regime: &'static str,
    wedge_bits: &'static str,
    dfr_bits: &'static str,
    status: &'static str,
}

const LADDER: [ChallengeTier; 11] = [
    ChallengeTier {
        params: Params { name: "BiVine-Chal-31", id: 101, o: 10, n: 30, k: 20, r_e: 6 },
        pq_bits: "30.6",
        sm_regime: "b=1 (n'=11) / 1-RowAnnih",
        wedge_bits: "68.5",
        dfr_bits: "2^-80",
        status: "CALIBRATION (solved in ~12s by high_bit_attacks)",
    },
    ChallengeTier {
        params: Params { name: "BiVine-Chal-37", id: 102, o: 12, n: 36, k: 24, r_e: 8 },
        pq_bits: "37.0",
        sm_regime: "b=1 (n'=14)",
        wedge_bits: "77.7",
        dfr_bits: "2^-80",
        status: "OPEN (workstation tier)",
    },
    ChallengeTier {
        params: Params { name: "BiVine-Chal-48", id: 103, o: 16, n: 48, k: 32, r_e: 11 },
        pq_bits: "47.6",
        sm_regime: "b=1 (n'=19)",
        wedge_bits: "91.9",
        dfr_bits: "2^-96",
        status: "OPEN (multi-node cluster tier)",
    },
    ChallengeTier {
        params: Params { name: "BiVine-Chal-56", id: 104, o: 18, n: 54, k: 36, r_e: 13 },
        pq_bits: "56.0",
        sm_regime: "b=1 (n'=23)",
        wedge_bits: "100.7",
        dfr_bits: "2^-96",
        status: "OPEN (GPU/HPC tier)",
    },
    ChallengeTier {
        params: Params { name: "BiVine-Chal-66", id: 105, o: 22, n: 66, k: 44, r_e: 16 },
        pq_bits: "66.3",
        sm_regime: "b=1 (n'=28)",
        wedge_bits: "114.0",
        dfr_bits: "2^-112",
        status: "OPEN (64-bit barrier)",
    },
    ChallengeTier {
        params: Params { name: "BiVine-Chal-86", id: 106, o: 28, n: 84, k: 56, r_e: 22 },
        pq_bits: "85.5",
        sm_regime: "b=2 (n'=34)",
        wedge_bits: "134.5",
        dfr_bits: "2^-112",
        status: "OPEN (first b=2 Support-Minors tier)",
    },
    ChallengeTier {
        params: Params { name: "BiVine-Chal-106", id: 107, o: 36, n: 108, k: 72, r_e: 28 },
        pq_bits: "106.4",
        sm_regime: "b=2 (n'=44)",
        wedge_bits: "158.5",
        dfr_bits: "2^-143",
        status: "OPEN (100-bit milestone)",
    },
    ChallengeTier {
        params: Params { name: "BiVine-Chal-132", id: 108, o: 46, n: 138, k: 92, r_e: 36 },
        pq_bits: "132.4",
        sm_regime: "b=1 (n'=61)",
        wedge_bits: "184.3",
        dfr_bits: "2^-175",
        status: "OPEN (NIST Level-1 threshold)",
    },
    ChallengeTier {
        params: Params::BIVINE_128,
        pq_bits: "134.4",
        sm_regime: "1-RowAnnih + Double-KKM b=2 (n'_eff=57.94)",
        wedge_bits: "223.1",
        dfr_bits: "2^-398",
        status: "OPEN (Production v2 NIST Level 1)",
    },
    ChallengeTier {
        params: Params::BIVINE_192,
        pq_bits: "197.2",
        sm_regime: "1-RowAnnih + Double-KKM b=3 (n'_eff=86.99)",
        wedge_bits: "285.8",
        dfr_bits: "2^-526",
        status: "OPEN (Production v2 NIST Level 3)",
    },
    ChallengeTier {
        params: Params::BIVINE_256,
        pq_bits: "262.1",
        sm_regime: "1-RowAnnih + Double-KKM b=4 (n'_eff=116.79)",
        wedge_bits: "340.3",
        dfr_bits: "2^-653",
        status: "OPEN (Production v2 NIST Level 5)",
    },
];

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn from_hex_32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

fn derive_challenge(tier: &ChallengeTier) -> (PublicKey, Vec<u8>, [u8; 32], [u8; 32]) {
    let p = tier.params;
    let seed = shake256_96(b"BiVine-CHALLENGE-v1-KEY", &[p.name.as_bytes(), &[p.id]]);
    let m = shake256_96(b"BiVine-CHALLENGE-v1-MSG", &[p.name.as_bytes(), &[p.id]]);
    let (pk, sk) = keygen_deterministic(p, &seed);
    let (ct, ss_enc) = encaps_deterministic(&pk, &m);
    assert_eq!(decaps(&sk, &ct), ss_enc, "challenge self-check failed");
    let ct_bytes = ct.to_bytes();
    let ss_commit = shake256_32(
        b"BiVine-CHAL-SS-COMMIT",
        &[p.name.as_bytes(), &pk.hash(), ss_enc.as_bytes()],
    );
    (pk, ct_bytes, *ss_enc.as_bytes(), ss_commit)
}

/// Publicly verify a candidate BipSS secret subspace pair `(O_L, O_R)` (each `n x o`, rank `o`)
/// directly against `pk` WITHOUT knowing the secret key: checks `rank(O_L) == o`, `rank(O_R) == o`,
/// and `O_L^T * M_i * O_R == 0` for EVERY `i in 0..K`!
fn verify_subspace_solution(pk: &PublicKey, ol: &Matrix, or_: &Matrix) -> bool {
    let p = pk.params();
    let n = p.n;
    let v = p.v();
    let o = p.o;
    if ol.rows() != n || ol.cols() != o || or_.rows() != n || or_.cols() != o {
        return false;
    }
    if ol.rank() != o || or_.rank() != o {
        return false;
    }
    let ol_t = ol.transpose();
    let or_t = or_.transpose();
    let mut l_buf = vec![Fp::ZERO; v * v];
    let mut p_buf = vec![Fp::ZERO; v * o];
    let mut q_buf = vec![Fp::ZERO; o * v];
    let mut acc = vec![0u32; n];
    let mut row_vec = vec![Fp::ZERO; n];

    for idx in 0..p.k {
        expand_public_blocks(p, pk.pk_seed(), idx, &mut l_buf, &mut p_buf, &mut q_buf);
        let r_blk = pk.r_block_slice(idx);
        for i in 0..o {
            let y = ol_t.row(i);
            acc.fill(0);
            for r in 0..v {
                let c = y[r].value();
                axpy_u32(&mut acc[..v], c, &l_buf[r * v..(r + 1) * v]);
                axpy_u32(&mut acc[v..], c, &p_buf[r * o..(r + 1) * o]);
            }
            for r in 0..o {
                let c = y[v + r].value();
                axpy_u32(&mut acc[..v], c, &q_buf[r * v..(r + 1) * v]);
                axpy_u32(&mut acc[v..], c, &r_blk[r * o..(r + 1) * o]);
            }
            for col in 0..n {
                row_vec[col] = Fp::from_u32(acc[col]);
            }
            for j in 0..o {
                if dot_fp(&row_vec, or_t.row(j)) != Fp::ZERO {
                    return false;
                }
            }
        }
    }
    true
}

fn generate_manifest() -> String {
    let mut out = String::new();
    out.push_str("# BiVine-Challenge Open Cryptanalytic Challenge Ladder (v2, F_251, r=3, K<=2o)\n");
    out.push_str("# Public verification commitments only (no secret keys or shared secrets stored).\n");
    out.push_str("# Verify KEM break:   --check-ss <tier> <64-hex-ss>\n");
    out.push_str("# Verify BipSS break: --check-key <tier> <ol_nxo.bin> <or_nxo.bin>\n\n");

    for tier in &LADDER {
        let p = tier.params;
        let (pk, ct_bytes, _ss, ss_commit) = derive_challenge(tier);
        let pk_bytes = pk.to_bytes();
        let pk_sha = shake256_32(b"", &[&pk_bytes]);
        let ct_sha = shake256_32(b"", &[&ct_bytes]);

        out.push_str(&format!("[{}]\n", p.name));
        out.push_str(&format!("id = {}\n", p.id));
        out.push_str(&format!("params = (q=251, o={}, n={}, K={}, rE={})\n", p.o, p.n, p.k, p.r_e));
        out.push_str(&format!("pq_security_bits = {}\n", tier.pq_bits));
        out.push_str(&format!("sm_bottleneck = {}\n", tier.sm_regime));
        out.push_str(&format!("wedge_key_bits = {}\n", tier.wedge_bits));
        out.push_str(&format!("dfr = {}\n", tier.dfr_bits));
        out.push_str(&format!("pk_bytes = {}\n", pk_bytes.len()));
        out.push_str(&format!("ct_bytes = {}\n", ct_bytes.len()));
        out.push_str(&format!("pk_shake256 = {}\n", to_hex(&pk_sha)));
        out.push_str(&format!("ct_shake256 = {}\n", to_hex(&ct_sha)));
        out.push_str(&format!("ss_commit = {}\n", to_hex(&ss_commit)));
        out.push_str(&format!("status = {}\n\n", tier.status));
    }
    out
}

fn find_tier(name: &str) -> &'static ChallengeTier {
    LADDER
        .iter()
        .find(|t| t.params.name == name)
        .unwrap_or_else(|| panic!("Unknown challenge tier '{name}'"))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let manifest_path = Path::new("challenges/manifest.txt");

    if args.iter().any(|a| a == "--verify-manifest") {
        let existing = fs::read_to_string(manifest_path)
            .expect("challenges/manifest.txt missing; run without flags first");
        let generated = generate_manifest();
        assert_eq!(existing, generated, "Challenge manifest mismatch!");
        // Also self-verify the BipSS public subspace verifier on BiVine-Chal-31
        let t0 = &LADDER[0];
        let seed = shake256_96(b"BiVine-CHALLENGE-v1-KEY", &[t0.params.name.as_bytes(), &[t0.params.id]]);
        let (pk, sk) = keygen_deterministic(t0.params, &seed);
        let v = t0.params.v();
        let o = t0.params.o;
        let mut ol = Matrix::zeros(t0.params.n, o);
        let mut or_ = Matrix::zeros(t0.params.n, o);
        for r in 0..v {
            for c in 0..o {
                ol.set(r, c, sk.s_l().get(r, c));
                or_.set(r, c, sk.s_r().get(r, c));
            }
        }
        for i in 0..o {
            ol.set(v + i, i, Fp::ONE);
            or_.set(v + i, i, Fp::ONE);
        }
        assert!(verify_subspace_solution(&pk, &ol, &or_), "valid key must verify");
        ol.set(0, 0, ol.get(0, 0) + Fp::ONE);
        assert!(!verify_subspace_solution(&pk, &ol, &or_), "tampered key must fail");

        println!("CHALLENGE MANIFEST VERIFIED: all 11 tiers (30.6 -> 262.1 bits PQ) + subspace verifier PASSED!");
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--export") {
        let name = args.get(pos + 1).expect("usage: --export <tier> <dir>");
        let dir = Path::new(args.get(pos + 2).expect("usage: --export <tier> <dir>"));
        let tier = find_tier(name);
        let (pk, ct_bytes, _ss, ss_commit) = derive_challenge(tier);
        fs::create_dir_all(dir).expect("create export dir");
        fs::write(dir.join("pk.bin"), pk.to_bytes()).expect("write pk.bin");
        fs::write(dir.join("ct.bin"), &ct_bytes).expect("write ct.bin");
        fs::write(dir.join("ss_commit.hex"), format!("{}\n", to_hex(&ss_commit))).expect("write ss_commit");
        println!("Exported {} (pk.bin, ct.bin, ss_commit.hex) to {}", name, dir.display());
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--check-ss") {
        let name = args.get(pos + 1).expect("usage: --check-ss <tier> <64-hex-ss>");
        let hex = args.get(pos + 2).expect("usage: --check-ss <tier> <64-hex-ss>");
        let cand_ss = from_hex_32(hex).expect("expected 64-char hex shared secret");
        let tier = find_tier(name);
        let (pk, _ct, _ss, expected_commit) = derive_challenge(tier);
        let got_commit = shake256_32(
            b"BiVine-CHAL-SS-COMMIT",
            &[tier.params.name.as_bytes(), &pk.hash(), &cand_ss],
        );
        if got_commit == expected_commit {
            println!("VALID KEM BREAK VERIFIED for {}!", name);
        } else {
            eprintln!("INVALID shared secret for {}.", name);
            std::process::exit(1);
        }
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--check-key") {
        let name = args.get(pos + 1).expect("usage: --check-key <tier> <ol.bin> <or.bin>");
        let ol_path = args.get(pos + 2).expect("usage: --check-key <tier> <ol.bin> <or.bin>");
        let or_path = args.get(pos + 3).expect("usage: --check-key <tier> <ol.bin> <or.bin>");
        let tier = find_tier(name);
        let (pk, _ct, _ss, _commit) = derive_challenge(tier);
        let ol_b = fs::read(ol_path).expect("read ol.bin");
        let or_b = fs::read(or_path).expect("read or.bin");
        let ol = Matrix::from_bytes(tier.params.n, tier.params.o, &ol_b).expect("parse O_L");
        let or_ = Matrix::from_bytes(tier.params.n, tier.params.o, &or_b).expect("parse O_R");
        if verify_subspace_solution(&pk, &ol, &or_) {
            println!("VALID BipSS KEY RECOVERY VERIFIED for {}!", name);
        } else {
            eprintln!("INVALID subspace solution for {}.", name);
            std::process::exit(1);
        }
        return;
    }

    // Default: generate challenges/manifest.txt and print ladder summary
    let text = generate_manifest();
    fs::create_dir_all("challenges").expect("create challenges dir");
    fs::write(manifest_path, &text).expect("write challenges/manifest.txt");
    println!("Wrote 11-tier BiVine-Challenge ladder to {}\n", manifest_path.display());
    println!(
        "{:<15} | {:>3} {:>3} {:>3} {:>2} | {:>10} | {:>10} | {:>9} | {:>8} | Status",
        "Tier", "o", "n", "K", "rE", "Min PQ", "Wedge Key", "PK", "CT"
    );
    println!("{}", "-".repeat(126));
    for t in &LADDER {
        let p = t.params;
        println!(
            "{:<15} | {:3} {:3} {:3} {:2} | {:>5} bits | {:>5} bits | {:6.1} KB | {:5.1} KB | {}",
            p.name,
            p.o,
            p.n,
            p.k,
            p.r_e,
            t.pq_bits,
            t.wedge_bits,
            p.pk_bytes() as f64 / 1024.0,
            p.ct_bytes() as f64 / 1024.0,
            t.status
        );
    }
}
