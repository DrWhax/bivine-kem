//! Known-answer vectors for BiVine-HPKE: RFC 9180 base mode with BiVine-KEM, HKDF-SHA256 and
//! ChaCha20-Poly1305, laid out like RFC 9180 Appendix A.
//!
//! Usage:
//!   cargo run --release --example gen_hpke_kat              # writes kat/bivine_hpke_kat.txt
//!   cargo run --release --example gen_hpke_kat -- --verify  # regenerates and compares bit-exact
//!
//! The generator does not trust the `hpke` module for the values it prints: it re-derives the key
//! schedule from the shared secret with the public `hkdf` module (RFC 9180 Section 5.1), checks
//! every ciphertext against a direct ChaCha20-Poly1305 call with `base_nonce XOR seq`, and checks
//! that the plain and the masked recipient both open every message and agree on every export.

use std::env;
use std::fs;
use std::path::Path;

use bivine_kem::chacha20poly1305::ChaCha20Poly1305;
use bivine_kem::hkdf::{self, Prk};
use bivine_kem::hpke::{self, setup_base_r, setup_base_r_masked_dfa, setup_base_s_deterministic};
use bivine_kem::kem::keygen_deterministic;
use bivine_kem::masked::MaskedSecretKey;
use bivine_kem::params::Params;
use bivine_kem::xof::{shake256_32, shake256_96};

const KDF_ID: u16 = 0x0001; // HKDF-SHA256
const AEAD_ID: u16 = 0x0003; // ChaCha20-Poly1305
const MODE_BASE: u8 = 0x00;
/// RFC 9180 Appendix A `info`: "Ode on a Grecian Urn".
const INFO: &[u8] = b"Ode on a Grecian Urn";
/// RFC 9180 Appendix A plaintext: "Beauty is truth, truth beauty".
const PT: &[u8] = b"Beauty is truth, truth beauty";
/// Sequence numbers printed, as in RFC 9180 Appendix A.
const SEQS: [u64; 6] = [0, 1, 2, 4, 255, 256];
/// RFC 9180 Appendix A exporter contexts, each with L = 32.
const EXPORTS: [&[u8]; 3] = [b"", &[0x00], b"TestContext"];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn labeled_extract(suite: &[u8; 10], salt: &[u8], label: &[u8], ikm: &[u8]) -> Prk {
    hkdf::extract_multi(salt, &[b"HPKE-v1", suite, label, ikm])
}

fn labeled_expand(suite: &[u8; 10], prk: &Prk, label: &[u8], info: &[u8], out: &mut [u8]) {
    let l = (out.len() as u16).to_be_bytes();
    prk.expand_multi(&[&l, b"HPKE-v1", suite, label, info], out).expect("expand length");
}

fn nonce_for(base_nonce: &[u8; 12], seq: u64) -> [u8; 12] {
    let mut n = *base_nonce;
    for (i, b) in seq.to_be_bytes().iter().enumerate() {
        n[4 + i] ^= b;
    }
    n
}

fn vector(params: Params, out: &mut String) {
    let label = |l: &[u8]| -> Vec<u8> { [b"BiVine-HPKE-KAT-".as_slice(), l].concat() };
    let keygen_seed = shake256_96(&label(b"KEYGEN"), &[&[params.id]]);
    let encaps_seed = shake256_96(&label(b"ENCAPS"), &[&[params.id]]);
    let mask_seed = shake256_32(&label(b"MASK"), &[&[params.id]]);
    let entropy = shake256_32(&label(b"ENTROPY"), &[&[params.id]]);

    let (pk, sk) = keygen_deterministic(params, &keygen_seed);
    let pk_bytes = pk.to_bytes();
    let sk_bytes = sk.to_bytes();
    let (enc, mut sender) = setup_base_s_deterministic(&pk, INFO, &encaps_seed);
    let enc_bytes = enc.to_bytes();
    let mut recipient = setup_base_r(&enc, &sk, INFO);
    let mut msk = MaskedSecretKey::from_secret_key(&sk, &mask_seed);
    let mut recipient_masked =
        setup_base_r_masked_dfa(&enc, &mut msk, INFO, &entropy).expect("masked SetupBaseR");

    // The shared secret, from the KEM directly (SetupBaseS consumed its own copy).
    let (_, ss) = bivine_kem::kem::encaps_deterministic(&pk, &encaps_seed);
    let ss = *ss.as_bytes();
    assert_eq!(bivine_kem::kem::decaps(&sk, &enc).as_bytes(), &ss, "decaps mismatch");

    // Key schedule, RFC 9180 Section 5.1, mode_base with empty psk and psk_id.
    let kem_id = hpke::kem_id(&params);
    let suite = hpke::suite_id(kem_id);
    assert_eq!(&suite[..4], b"HPKE");
    assert_eq!(&suite[4..], &[(kem_id >> 8) as u8, kem_id as u8, 0x00, 0x01, 0x00, 0x03]);
    let psk_id_hash = labeled_extract(&suite, b"", b"psk_id_hash", b"");
    let info_hash = labeled_extract(&suite, b"", b"info_hash", INFO);
    let ks_context = [&[MODE_BASE][..], psk_id_hash.as_bytes(), info_hash.as_bytes()].concat();
    let secret = labeled_extract(&suite, &ss, b"secret", b"");
    let mut key = [0u8; 32];
    let mut base_nonce = [0u8; 12];
    let mut exporter_secret = [0u8; 32];
    labeled_expand(&suite, &secret, b"key", &ks_context, &mut key);
    labeled_expand(&suite, &secret, b"base_nonce", &ks_context, &mut base_nonce);
    labeled_expand(&suite, &secret, b"exp", &ks_context, &mut exporter_secret);

    let toy = params.id == Params::TOY.id;
    out.push_str(&format!("[{}]\n", params.name));
    out.push_str(&format!("mode = {MODE_BASE}\n"));
    out.push_str(&format!("kem_id = {kem_id:04x}\n"));
    out.push_str(&format!("kdf_id = {KDF_ID:04x}\n"));
    out.push_str(&format!("aead_id = {AEAD_ID:04x}\n"));
    out.push_str(&format!("info = {}\n", hex(INFO)));
    out.push_str(&format!("keygen_seed = {}\n", hex(&keygen_seed)));
    out.push_str(&format!("skRm = {}\n", hex(&sk_bytes)));
    if toy {
        out.push_str(&format!("pkRm = {}\n", hex(&pk_bytes)));
    }
    out.push_str(&format!("pkRm_len = {}\n", pk_bytes.len()));
    out.push_str(&format!("pkRm_shake256 = {}\n", hex(&shake256_32(b"", &[&pk_bytes]))));
    out.push_str(&format!("encaps_seed = {}\n", hex(&encaps_seed)));
    if toy {
        out.push_str(&format!("enc = {}\n", hex(&enc_bytes)));
    }
    out.push_str(&format!("enc_len = {}\n", enc_bytes.len()));
    out.push_str(&format!("enc_shake256 = {}\n", hex(&shake256_32(b"", &[&enc_bytes]))));
    out.push_str(&format!("shared_secret = {}\n", hex(&ss)));
    out.push_str(&format!("key_schedule_context = {}\n", hex(&ks_context)));
    out.push_str(&format!("secret = {}\n", hex(secret.as_bytes())));
    out.push_str(&format!("key = {}\n", hex(&key)));
    out.push_str(&format!("base_nonce = {}\n", hex(&base_nonce)));
    out.push_str(&format!("exporter_secret = {}\n\n", hex(&exporter_secret)));

    let aead = ChaCha20Poly1305::new(&key);
    for seq in 0..=*SEQS.last().unwrap() {
        let aad = format!("Count-{seq}");
        assert_eq!(sender.seq(), seq);
        let ct = sender.seal(aad.as_bytes(), PT).expect("seal");

        let nonce = nonce_for(&base_nonce, seq);
        let mut direct = PT.to_vec();
        let tag = aead.encrypt_in_place_detached(&nonce, aad.as_bytes(), &mut direct).expect("aead");
        direct.extend_from_slice(&tag);
        assert_eq!(ct, direct, "seq {seq}: HPKE seal differs from the re-derived key schedule");
        assert_eq!(&*recipient.open(aad.as_bytes(), &ct).expect("open"), PT, "seq {seq}: open");
        assert_eq!(&*recipient_masked.open(aad.as_bytes(), &ct).expect("open"), PT, "seq {seq}: masked open");

        if SEQS.contains(&seq) {
            out.push_str(&format!("seq = {seq}\n"));
            out.push_str(&format!("pt = {}\n", hex(PT)));
            out.push_str(&format!("aad = {}\n", hex(aad.as_bytes())));
            out.push_str(&format!("nonce = {}\n", hex(&nonce)));
            out.push_str(&format!("ct = {}\n\n", hex(&ct)));
        }
    }

    let exp_prk = Prk::from_bytes(exporter_secret);
    for ctx in EXPORTS {
        let mut v = [0u8; 32];
        sender.export(ctx, &mut v).expect("export");
        let mut direct = [0u8; 32];
        labeled_expand(&suite, &exp_prk, b"sec", ctx, &mut direct);
        assert_eq!(v, direct, "export differs from the re-derived exporter_secret");
        let mut r = [0u8; 32];
        recipient.export(ctx, &mut r).expect("export");
        assert_eq!(v, r, "recipient export");
        recipient_masked.export(ctx, &mut r).expect("export");
        assert_eq!(v, r, "masked recipient export");
        out.push_str(&format!("exporter_context = {}\n", hex(ctx)));
        out.push_str("L = 32\n");
        out.push_str(&format!("exported_value = {}\n\n", hex(&v)));
    }
}

fn generate() -> String {
    let mut out = String::new();
    out.push_str("# BiVine-HPKE known-answer vectors: RFC 9180 base mode, laid out like RFC 9180 Appendix A.\n");
    out.push_str("# KEM: BiVine-KEM v3, kem_id = 0xFF00 | params.id (an unregistered placeholder).\n");
    out.push_str("# KDF: HKDF-SHA256 (0x0001). AEAD: ChaCha20-Poly1305 (0x0003). psk and psk_id are empty.\n");
    out.push_str("# keygen_seed / encaps_seed are the 96-byte inputs of keygen_deterministic / encaps_deterministic.\n");
    out.push_str("# pkRm and enc are given in full for BiVine-Toy; *_shake256 is SHAKE256-256 of the wire bytes.\n");
    out.push_str("# aad at sequence number s is \"Count-s\"; every exporter value has L = 32.\n");
    out.push_str("# Regenerate: cargo run --release --example gen_hpke_kat (add -- --verify to compare).\n\n");
    for params in [Params::TOY, Params::BIVINE_128, Params::BIVINE_192, Params::BIVINE_256] {
        vector(params, &mut out);
    }
    out
}

fn main() {
    let verify = env::args().any(|a| a == "--verify");
    let path = Path::new("kat/bivine_hpke_kat.txt");
    let generated = generate();
    if verify {
        let existing = fs::read_to_string(path).expect("kat/bivine_hpke_kat.txt missing; run without --verify first");
        assert!(
            existing == generated,
            "HPKE KAT VERIFICATION FAILED: generated vectors differ from kat/bivine_hpke_kat.txt"
        );
        println!("HPKE KAT VERIFICATION PASSED: all four parameter sets match kat/bivine_hpke_kat.txt");
    } else {
        fs::write(path, &generated).expect("write kat/bivine_hpke_kat.txt");
        println!("Wrote {} ({} bytes)", path.display(), generated.len());
    }
}
