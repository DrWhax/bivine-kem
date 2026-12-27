//! NIST-style Known-Answer Test (KAT) generator and verifier for BiVine-KEM.
//!
//! Usage:
//!   cargo run --release --example gen_kat            # generates kat/bivine_kem_kat.rsp
//!   cargo run --release --example gen_kat -- --verify # verifies kat/bivine_kem_kat.rsp bit-exact

use std::env;
use std::fs;
use std::path::Path;

use bivine_kem::kem::{
    Ciphertext, PublicKey, SecretKey, decaps, encaps_deterministic, keygen_deterministic,
};
use bivine_kem::masked::{MaskedSecretKey, decaps_masked_dfa};
use bivine_kem::params::Params;
use bivine_kem::xof::{shake256_32, shake256_96};

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn generate_kat_text() -> String {
    let mut out = String::new();
    out.push_str("# BiVine-KEM Deterministic Known-Answer Test Vectors (NIST-PQC .rsp format)\n");
    out.push_str("# Digests are SHAKE256-256 over canonical serialized bytes.\n\n");

    let sets = [
        (Params::TOY, 3u32),
        (Params::BIVINE_128, 2u32),
        (Params::BIVINE_192, 1u32),
        (Params::BIVINE_256, 1u32),
    ];

    for (params, count) in sets {
        out.push_str(&format!("[{}]\n", params.name));
        out.push_str(&format!("pk_bytes = {}\n", params.pk_bytes()));
        out.push_str(&format!("sk_bytes = {}\n", params.sk_bytes()));
        out.push_str(&format!("ct_bytes = {}\n\n", params.ct_bytes()));

        for idx in 0..count {
            let seed = shake256_96(b"BiVine-KAT-SEED", &[&[params.id], &idx.to_le_bytes()]);
            let m = shake256_96(b"BiVine-KAT-MSG", &[&[params.id], &idx.to_le_bytes()]);
            let mask_seed = shake256_32(b"BiVine-KAT-MASK", &[&[params.id], &idx.to_le_bytes()]);
            let ent = shake256_32(b"BiVine-KAT-ENT", &[&[params.id], &idx.to_le_bytes()]);

            let (pk, sk) = keygen_deterministic(params, &seed);
            let pk_bytes = pk.to_bytes();
            let sk_bytes = sk.to_bytes();
            let pk2 = PublicKey::from_bytes(params, &pk_bytes).expect("PK roundtrip");
            let sk2 = SecretKey::from_bytes(params, &sk_bytes).expect("SK roundtrip");

            let (ct, ss_enc) = encaps_deterministic(&pk2, &m);
            let ct_bytes = ct.to_bytes();
            let ct2 = Ciphertext::from_bytes(params, &ct_bytes).expect("CT roundtrip");

            let ss_dec = decaps(&sk2, &ct2);
            assert_eq!(ss_enc, ss_dec, "KAT decaps mismatch!");

            let msk = MaskedSecretKey::from_secret_key(&sk2, &mask_seed);
            let msk_bytes = msk.to_bytes();
            let mut msk2 = MaskedSecretKey::from_bytes(params, &msk_bytes, &ent).expect("MSK roundtrip");
            let ss_mdec = decaps_masked_dfa(&mut msk2, &ct2, &ent).expect("Masked DFA decaps");
            assert_eq!(ss_enc, ss_mdec, "KAT masked decaps mismatch!");

            let pk_sha = shake256_32(b"", &[&pk_bytes]);
            let sk_sha = shake256_32(b"", &[&sk_bytes]);
            let ct_sha = shake256_32(b"", &[&ct_bytes]);

            out.push_str(&format!("count = {idx}\n"));
            out.push_str(&format!("seed = {}\n", to_hex(&seed)));
            out.push_str(&format!("m = {}\n", to_hex(&m)));
            out.push_str(&format!("pk_shake256 = {}\n", to_hex(&pk_sha)));
            out.push_str(&format!("sk_shake256 = {}\n", to_hex(&sk_sha)));
            out.push_str(&format!("ct_shake256 = {}\n", to_hex(&ct_sha)));
            out.push_str(&format!("ss = {}\n\n", to_hex(ss_enc.as_bytes())));
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let verify_mode = args.iter().any(|a| a == "--verify");
    let kat_path = Path::new("kat/bivine_kem_kat.rsp");
    let generated = generate_kat_text();

    if verify_mode {
        let existing = fs::read_to_string(kat_path)
            .expect("kat/bivine_kem_kat.rsp missing; run without --verify first");
        assert_eq!(
            existing, generated,
            "KAT VERIFICATION FAILED: generated vectors diverged from kat/bivine_kem_kat.rsp!"
        );
        println!("KAT VERIFICATION PASSED: all BiVine-Toy/128/192/256 vectors match kat/bivine_kem_kat.rsp bit-for-bit!");
    } else {
        fs::create_dir_all("kat").expect("create kat dir");
        fs::write(kat_path, &generated).expect("write kat/bivine_kem_kat.rsp");
        println!("Wrote deterministic KAT vectors to {}", kat_path.display());
    }
}
