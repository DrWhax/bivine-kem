//! End-to-end tests of BiVine-PKE as HPKE base mode (BiVine-KEM, HKDF-SHA256,
//! ChaCha20-Poly1305): round trips, wire format, tampering, wrong keys, `info`, export, and the
//! masked decryption path.

use bivine_kem::field::Fp;
use bivine_kem::hpke::{self, HpkeError, RecipientContext, SenderContext};
use bivine_kem::kem::{
    Ciphertext, PublicKey, SecretKey, encaps_deterministic, keygen_deterministic,
};
use bivine_kem::masked::MaskedSecretKey;
use bivine_kem::params::{ENCAPS_SEED_BYTES, KEYGEN_SEED_BYTES, Params};
use bivine_kem::pke::{
    PkeCiphertext, TAG_BYTES, decrypt, decrypt_masked, decrypt_masked_dfa, encrypt,
    encrypt_deterministic,
};

fn keypair(params: Params, tag: u8) -> (PublicKey, SecretKey) {
    keygen_deterministic(params, &[tag; KEYGEN_SEED_BYTES])
}

fn msg(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 31 + 7) as u8).collect()
}

#[test]
fn round_trip_wire_format_and_masked_path_toy_and_level1() {
    for params in [Params::TOY, Params::BIVINE_128] {
        let (pk, sk) = keypair(params, 0x21);
        let mut msk = MaskedSecretKey::from_secret_key(&sk, &[0x5Eu8; 32]);
        for (len, m_byte) in [
            (0usize, 0x01u8),
            (1, 0x02),
            (63, 0x03),
            (64, 0x04),
            (1000, 0x05),
        ] {
            let pt = msg(len);
            let aad = b"header";
            let m = [m_byte; ENCAPS_SEED_BYTES];
            let ct = encrypt_deterministic(&pk, &pt, aad, &m);

            // Wire format: enc (n*n) || body (len) || tag (16).
            let bytes = ct.to_bytes();
            assert_eq!(bytes.len(), params.ct_bytes() + len + TAG_BYTES);
            assert_eq!(&bytes[..params.ct_bytes()], &ct.kem_ct.to_bytes()[..]);
            assert_eq!(
                &bytes[params.ct_bytes()..params.ct_bytes() + len],
                &ct.body[..]
            );
            assert_eq!(&bytes[bytes.len() - TAG_BYTES..], &ct.tag[..]);
            if len > 0 {
                assert_ne!(ct.body, pt, "body must be encrypted");
            }
            let parsed = PkeCiphertext::from_bytes(params, &bytes).expect("parse");
            assert_eq!(parsed, ct);

            assert_eq!(decrypt(&sk, &parsed, aad).expect("decrypt").as_slice(), &pt[..]);
            let fresh = [len as u8; 32];
            assert_eq!(
                decrypt_masked_dfa(&mut msk, &parsed, aad, &fresh)
                    .expect("no fault")
                    .expect("valid tag")
                    .as_slice(),
                &pt[..]
            );
            assert_eq!(
                decrypt_masked(&mut msk, &parsed, aad)
                    .expect("no fault")
                    .expect("valid tag")
                    .as_slice(),
                &pt[..]
            );
        }
    }
}

#[test]
fn pke_is_hpke_single_shot_with_empty_info() {
    let params = Params::TOY;
    let (pk, sk) = keypair(params, 0x33);
    let m = [0x44u8; ENCAPS_SEED_BYTES];
    let pt = b"single-shot HPKE";
    let aad = b"aad";

    let pke_ct = encrypt_deterministic(&pk, pt, aad, &m);
    let (enc, ct) = hpke::seal_base_deterministic(&pk, b"", aad, pt, &m).unwrap();
    assert_eq!(enc, pke_ct.kem_ct);
    assert_eq!(ct, pke_ct.hpke_ct());
    let mut wire = enc.to_bytes();
    wire.extend_from_slice(&ct);
    assert_eq!(wire, pke_ct.to_bytes());

    assert_eq!(hpke::open_base(&enc, &sk, b"", aad, &ct).unwrap().as_slice(), &pt[..]);
    // A non-empty info changes the key schedule, so the PKE (info = "") cannot open it.
    let (enc_i, ct_i) = hpke::seal_base_deterministic(&pk, b"some info", aad, pt, &m).unwrap();
    assert_eq!(enc_i, enc, "info does not affect Encap");
    assert_ne!(ct_i, ct);
    assert_eq!(
        hpke::open_base(&enc_i, &sk, b"some info", aad, &ct_i).unwrap().as_slice(),
        &pt[..]
    );
    assert!(matches!(
        hpke::open_base(&enc_i, &sk, b"", aad, &ct_i),
        Err(HpkeError::OpenError)
    ));
}

#[test]
fn tampering_and_wrong_key_are_rejected() {
    let params = Params::TOY;
    let (pk, sk) = keypair(params, 0x55);
    let (_pk2, sk2) = keypair(params, 0x56);
    let mut msk = MaskedSecretKey::from_secret_key(&sk, &[0x11u8; 32]);
    let pt = msg(100);
    let aad = b"bound header";
    let ct = encrypt_deterministic(&pk, &pt, aad, &[0x66u8; ENCAPS_SEED_BYTES]);
    assert_eq!(decrypt(&sk, &ct, aad).unwrap().as_slice(), &pt[..]);

    let mut variants: Vec<(&str, PkeCiphertext)> = Vec::new();
    for pos in [0usize, 17, params.ct_bytes() - 1] {
        let mut t = ct.clone();
        t.kem_ct.c.data_mut()[pos] += Fp::ONE;
        variants.push(("enc", t));
    }
    for pos in [0usize, 50, 99] {
        let mut t = ct.clone();
        t.body[pos] ^= 0x01;
        variants.push(("body", t));
    }
    for pos in [0usize, 7, 15] {
        let mut t = ct.clone();
        t.tag[pos] ^= 0x80;
        variants.push(("tag", t));
    }
    {
        let mut t = ct.clone();
        t.body.pop();
        variants.push(("truncated body", t));
        let mut t = ct.clone();
        t.body.push(0);
        variants.push(("extended body", t));
    }
    for (what, t) in &variants {
        assert!(decrypt(&sk, t, aad).is_none(), "tampered {what} accepted");
        assert!(
            decrypt_masked_dfa(&mut msk, t, aad, &[0x22u8; 32])
                .unwrap()
                .is_none(),
            "tampered {what} accepted by the masked path"
        );
    }

    // Wrong AAD.
    assert!(decrypt(&sk, &ct, b"other header").is_none());
    assert!(decrypt(&sk, &ct, b"").is_none());
    assert!(
        decrypt_masked_dfa(&mut msk, &ct, b"other header", &[0x23u8; 32])
            .unwrap()
            .is_none()
    );

    // Wrong recipient key.
    assert!(decrypt(&sk2, &ct, aad).is_none());

    // Serialized truncation and extension.
    let bytes = ct.to_bytes();
    assert!(
        PkeCiphertext::from_bytes(params, &bytes[..params.ct_bytes() + TAG_BYTES - 1]).is_none()
    );
    for cut in [bytes.len() - 1, params.ct_bytes() + TAG_BYTES] {
        let t = PkeCiphertext::from_bytes(params, &bytes[..cut]).expect("long enough to parse");
        assert!(decrypt(&sk, &t, aad).is_none());
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(
        decrypt(
            &sk,
            &PkeCiphertext::from_bytes(params, &longer).unwrap(),
            aad
        )
        .is_none()
    );
    // Every byte of enc is a field element: a changed byte parses, and decryption fails.
    let mut bad = bytes.clone();
    bad[3] ^= 0xFB;
    let parsed = PkeCiphertext::from_bytes(params, &bad).expect("every byte is a field element");
    assert!(decrypt(&sk, &parsed, aad).is_none());
    // Wrong parameter set: the lengths no longer line up with a valid ciphertext.
    let other = PkeCiphertext::from_bytes(Params::BIVINE_128, &bytes);
    assert!(other.is_none());
}

#[test]
fn randomized_encryption_differs_and_decrypts() {
    let params = Params::TOY;
    let (pk, sk) = keypair(params, 0x77);
    let a = encrypt(&pk, b"same message", b"").unwrap();
    let b = encrypt(&pk, b"same message", b"").unwrap();
    assert_ne!(a.to_bytes(), b.to_bytes());
    assert_eq!(decrypt(&sk, &a, b"").unwrap().as_slice(), b"same message");
    assert_eq!(decrypt(&sk, &b, b"").unwrap().as_slice(), b"same message");

    // The deterministic API is reproducible for a fixed seed.
    let m = [0x99u8; ENCAPS_SEED_BYTES];
    assert_eq!(
        encrypt_deterministic(&pk, b"x", b"y", &m),
        encrypt_deterministic(&pk, b"x", b"y", &m)
    );
}

#[test]
fn multi_message_context_info_and_export() {
    let params = Params::TOY;
    let (pk, sk) = keypair(params, 0x88);
    let info = b"application info";
    let m = [0xA1u8; ENCAPS_SEED_BYTES];
    let (enc, mut sender) = hpke::setup_base_s_deterministic(&pk, info, &m);
    let mut recipient = hpke::setup_base_r(&enc, &sk, info);

    let cts: Vec<Vec<u8>> = (0..5u8)
        .map(|i| sender.seal(&[i], &msg(10 + i as usize)).unwrap())
        .collect();
    assert_eq!(sender.seq(), 5);
    // Same plaintext length and key but different nonces: ciphertexts differ.
    assert_ne!(cts[0][..10], cts[1][..10]);

    // Opening out of order fails (the nonce is bound to the sequence number) and does not
    // advance the recipient.
    assert_eq!(recipient.open(&[1], &cts[1]), Err(HpkeError::OpenError));
    assert_eq!(recipient.seq(), 0);
    for (i, ct) in cts.iter().enumerate() {
        assert_eq!(recipient.open(&[i as u8], ct).unwrap().as_slice(), &msg(10 + i)[..]);
    }
    assert_eq!(recipient.seq(), 5);

    // Export agrees between the roles and depends on exporter_context, L and info.
    let mut e_s = [0u8; 48];
    let mut e_r = [0u8; 48];
    sender.export(b"ctx-1", &mut e_s).unwrap();
    recipient.export(b"ctx-1", &mut e_r).unwrap();
    assert_eq!(e_s, e_r);
    let mut e_other = [0u8; 48];
    recipient.export(b"ctx-2", &mut e_other).unwrap();
    assert_ne!(e_other, e_s);
    let mut too_long = vec![0u8; hpke::MAX_EXPORT_LEN + 1];
    assert_eq!(
        sender.export(b"", &mut too_long),
        Err(HpkeError::ExportTooLong)
    );

    let recipient_wrong_info = hpke::setup_base_r(&enc, &sk, b"other info");
    let mut e_wrong = [0u8; 48];
    recipient_wrong_info.export(b"ctx-1", &mut e_wrong).unwrap();
    assert_ne!(e_wrong, e_s);

    // Single-shot export.
    let mut sent = [0u8; 32];
    let enc2 = hpke::send_export_deterministic(&pk, info, b"exp", &mut sent, &m).unwrap();
    let mut received = [0u8; 32];
    hpke::receive_export(&enc2, &sk, info, b"exp", &mut received).unwrap();
    assert_eq!(sent, received);
    let mut sent_os = [0u8; 32];
    let enc3 = hpke::send_export(&pk, info, b"exp", &mut sent_os).unwrap();
    let mut received_os = [0u8; 32];
    hpke::receive_export(&enc3, &sk, info, b"exp", &mut received_os).unwrap();
    assert_eq!(sent_os, received_os);
    assert_ne!(sent_os, sent);
}

#[test]
fn key_schedule_from_shared_secret_matches_setup_and_binds_kem_id() {
    let params = Params::TOY;
    let (pk, sk) = keypair(params, 0x99);
    let m = [0xB2u8; ENCAPS_SEED_BYTES];
    let info = b"bare-metal caller";

    // A caller that runs the KEM itself gets the same context as SetupBaseS / SetupBaseR.
    let (enc, ss) = encaps_deterministic(&pk, &m);
    let manual = SenderContext::from_shared_secret(params, &ss, info);
    let (enc_setup, setup) = hpke::setup_base_s_deterministic(&pk, info, &m);
    assert_eq!(enc, enc_setup);
    let (mut a, mut b) = ([0u8; 32], [0u8; 32]);
    manual.export(b"", &mut a).unwrap();
    setup.export(b"", &mut b).unwrap();
    assert_eq!(a, b);

    let ss_r = bivine_kem::kem::decaps(&sk, &enc);
    let manual_r = RecipientContext::from_shared_secret(params, &ss_r, info);
    let mut c = [0u8; 32];
    manual_r.export(b"", &mut c).unwrap();
    assert_eq!(a, c);

    // The same shared secret under another parameter set's kem_id gives unrelated keys.
    let other = SenderContext::from_shared_secret(Params::BIVINE_128, &ss, info);
    let mut d = [0u8; 32];
    other.export(b"", &mut d).unwrap();
    assert_ne!(a, d);
}

#[test]
fn masked_recipient_matches_unmasked_and_reports_faults() {
    let params = Params::TOY;
    let (pk, sk) = keypair(params, 0xAA);
    let mut msk = MaskedSecretKey::from_secret_key(&sk, &[0x3Cu8; 32]);
    let info = b"masked";
    let (enc, ct) = hpke::seal_base_deterministic(
        &pk,
        info,
        b"aad",
        b"masked payload",
        &[0xC3u8; ENCAPS_SEED_BYTES],
    )
    .unwrap();

    let r = hpke::setup_base_r_masked_dfa(&enc, &mut msk, info, &[0x01u8; 32]).unwrap();
    let u = hpke::setup_base_r(&enc, &sk, info);
    let (mut a, mut b) = ([0u8; 32], [0u8; 32]);
    r.export(b"x", &mut a).unwrap();
    u.export(b"x", &mut b).unwrap();
    assert_eq!(a, b);

    assert_eq!(
        hpke::open_base_masked_dfa(&enc, &mut msk, info, b"aad", &ct, &[0x02u8; 32]).unwrap().as_slice(),
        b"masked payload"
    );
    let mut r_os = hpke::setup_base_r_masked(&enc, &mut msk, info).unwrap();
    assert_eq!(r_os.open(b"aad", &ct).unwrap().as_slice(), b"masked payload");

    // An invalid enc goes through implicit rejection: no fault, but the AEAD fails.
    let mut bad_enc: Ciphertext = enc.clone();
    bad_enc.c.data_mut()[5] += Fp::ONE;
    assert_eq!(
        hpke::open_base_masked_dfa(&bad_enc, &mut msk, info, b"aad", &ct, &[0x03u8; 32]),
        Err(HpkeError::OpenError)
    );

    // A corrupted key share is detected by the masked decapsulation and reported as a fault.
    let pke_ct = encrypt_deterministic(&pk, b"fault", b"", &[0xD4u8; ENCAPS_SEED_BYTES]);
    msk.fi_corrupt_share_for_testing();
    assert!(decrypt_masked_dfa(&mut msk, &pke_ct, b"", &[0x04u8; 32]).is_err());
    assert!(matches!(
        hpke::setup_base_r_masked_dfa(&enc, &mut msk, info, &[0x05u8; 32]),
        Err(HpkeError::Fault(_))
    ));
}
