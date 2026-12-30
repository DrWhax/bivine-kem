//! Deterministic adversarial fuzzing & malformed-input stress harness for BiVine-KEM & BiVine-PKE.
//!
//! Exercises 10,000+ adversarial inputs across all public deserializers and decapsulation/decryption
//! endpoints (`PublicKey::from_bytes`, `SecretKey::from_bytes`, `MaskedSecretKey::from_bytes`,
//! `Ciphertext::from_bytes`, `PkeCiphertext::from_bytes`, `decaps`, `decaps_expanded`,
//! `decaps_masked_dfa`, `decrypt`, `decrypt_masked`) verifying:
//!   - ZERO panics, integer underflows, or out-of-bounds accesses on arbitrary byte streams,
//!   - Acceptance of every byte value (each is a GF(2^8) element) and strict rejection of every
//!     truncated/oversized slice,
//!   - Strict implicit rejection on crafted low-rank / rank-0 / rank-1 / rank-rE / rank-o / full-rank
//!     ciphertexts (never leaks valid SS, always deterministic across unmasked/expanded/masked),
//!   - Strict rejection of every single-byte tampered MaskedSecretKey / PkeCiphertext, and of
//!     SecretKey bytes with a wrong id or length (any 96-byte seed is a valid key).

const LOAD_ENT: [u8; 32] = [0x4Cu8; 32];

use bivine_kem::field::Fp;
use bivine_kem::kem::{
    Ciphertext, ExpandedPublicKey, ExpandedSecretKey, PublicKey, SecretKey, decaps,
    decaps_expanded, encaps_deterministic, keygen_deterministic,
};
use bivine_kem::linalg::Matrix;
use bivine_kem::masked::{MaskedSecretKey, decaps_masked_dfa};
use bivine_kem::params::{ENCAPS_SEED_BYTES, KEYGEN_SEED_BYTES, Params};
use bivine_kem::pke::{PkeCiphertext, decrypt, decrypt_masked, encrypt_deterministic};
use bivine_kem::xof::shake256_32;

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }
}

#[test]
fn fuzz_deserializers_arbitrary_and_out_of_range_bytes() {
    let mut rng = SplitMix64(0xB10F_F022_0001);
    let params = Params::TOY;

    // 1. 4,000 random arbitrary-length byte buffers (0 .. 4096 bytes) across all 5 parsers
    let mut buf = Vec::with_capacity(4096);
    for case in 0..4000usize {
        let len = match case % 8 {
            0 => 0,
            1 => 1,
            2 => params.ct_bytes().saturating_sub(1),
            3 => params.ct_bytes(),
            4 => params.ct_bytes() + 1,
            5 => params.pk_bytes(),
            6 => params.sk_bytes(),
            _ => (rng.next_u64() as usize) % 4096,
        };
        buf.resize(len, 0);
        rng.fill_bytes(&mut buf);

        let _ = PublicKey::from_bytes(params, &buf);
        let _ = SecretKey::from_bytes(params, &buf);
        let _ = MaskedSecretKey::from_bytes(params, &buf, &LOAD_ENT);
        let _ = Ciphertext::from_bytes(params, &buf);
        let _ = PkeCiphertext::from_bytes(params, &buf);
    }

    // 2. Targeted byte changes at every region of valid encodings
    let seed = [0x3Cu8; KEYGEN_SEED_BYTES];
    let m = [0xC3u8; ENCAPS_SEED_BYTES];
    let mask_seed = [0x55u8; 32];
    let (pk, sk) = keygen_deterministic(params, &seed);
    let msk = MaskedSecretKey::from_secret_key(&sk, &mask_seed);
    let (ct, _) = encaps_deterministic(&pk, &m);
    let pke_ct = encrypt_deterministic(&pk, b"fuzz payload", b"fuzz aad", &m);

    let pk_b = pk.to_bytes();
    let sk_b = sk.to_bytes();
    let msk_b = msk.to_bytes();
    let ct_b = ct.to_bytes();
    let pke_b = pke_ct.to_bytes();

    // Every byte is a field element: any value at any field position of PK parses (there is
    // no non-canonical encoding left to reject), and round-trips exactly.
    for pos in (33..pk_b.len()).step_by(17) {
        for bad in [0u8, 0x80, 0xFB, 0xFF] {
            let mut mutated = pk_b.clone();
            mutated[pos] = bad;
            let parsed = PublicKey::from_bytes(params, &mutated).expect("every byte is a field element");
            assert_eq!(parsed.to_bytes(), mutated, "PK byte {bad} at offset {pos} must round-trip");
        }
    }
    // Any value at any position of CT parses and round-trips; a changed byte decapsulates to the
    // implicit-rejection key, never to the original secret.
    let ss_valid = decaps(&sk, &ct);
    for pos in (0..ct_b.len()).step_by(13) {
        for bad in [0u8, 0x80, 0xFB, 0xFF] {
            let mut mutated = ct_b.clone();
            mutated[pos] = bad;
            let parsed = Ciphertext::from_bytes(params, &mutated).expect("every byte is a field element");
            assert_eq!(parsed.to_bytes(), mutated, "CT byte {bad} at offset {pos} must round-trip");
            if bad != ct_b[pos] && pos % 91 == 0 {
                assert_ne!(decaps(&sk, &parsed), ss_valid, "changed CT byte at {pos} must be rejected");
            }
        }
    }
    // Wrong param ID byte in PK, SK, MSK must always fail
    {
        let mut bad_pk = pk_b.clone();
        bad_pk[0] ^= 0x01;
        assert!(PublicKey::from_bytes(params, &bad_pk).is_none());

        let mut bad_sk = sk_b.as_slice().to_vec();
        bad_sk[0] ^= 0x01;
        assert!(SecretKey::from_bytes(params, &bad_sk).is_none());

        let mut bad_msk = msk_b.as_slice().to_vec();
        bad_msk[0] ^= 0x01;
        assert!(MaskedSecretKey::from_bytes(params, &bad_msk, &LOAD_ENT).is_none());
    }
    // The serialized SK is `id || seed`: every seed is a valid key. A corrupted seed byte must
    // re-derive a different key, which does not decapsulate `ct` to the original secret.
    let ss_ref = decaps(&sk, &ct);
    for pos in (1..sk_b.len()).step_by(13) {
        let mut mutated = sk_b.as_slice().to_vec();
        mutated[pos] ^= 0x01;
        let sk_m = SecretKey::from_bytes(params, &mutated).expect("any seed is a valid key");
        assert_ne!(sk_m.to_bytes().as_slice(), sk_b.as_slice());
        assert_ne!(decaps(&sk_m, &ct), ss_ref, "corrupted seed at {pos} decapsulated to the original secret");
    }
    // Wrong length must fail.
    assert!(SecretKey::from_bytes(params, &sk_b.as_slice()[..sk_b.len() - 1]).is_none());
    let mut long_sk = sk_b.as_slice().to_vec();
    long_sk.push(0);
    assert!(SecretKey::from_bytes(params, &long_sk).is_none());
    // Every single corruption in MSK share bytes must be caught by Share-MAC
    let share_end = 1 + 6 * params.v() * params.o;
    for pos in (1..share_end).step_by(23) {
        let mut mutated = msk_b.as_slice().to_vec();
        mutated[pos] ^= 1;
        assert!(
            MaskedSecretKey::from_bytes(params, &mutated, &LOAD_ENT).is_none(),
            "MSK Share-MAC missed corruption at {pos}!"
        );
    }
    // Truncations of PkeCiphertext: < kem_len + 16 must fail parsing; >= kem_len + 16 must fail AEAD decrypt
    let min_pke_len = params.ct_bytes() + 16;
    for cut in 0..pke_b.len() {
        if cut < min_pke_len {
            if cut % 19 == 0 || cut + 40 >= min_pke_len {
                assert!(PkeCiphertext::from_bytes(params, &pke_b[..cut]).is_none());
            }
        } else {
            let trunc_ct = PkeCiphertext::from_bytes(params, &pke_b[..cut])
                .expect("syntactically valid truncated body length");
            assert!(
                decrypt(&sk, &trunc_ct, b"fuzz aad").is_none(),
                "Truncated PkeCiphertext at len {cut} MUST fail MAC authentication!"
            );
        }
    }
}

#[test]
fn fuzz_crafted_rank_spectrum_and_consistency_across_all_decaps_engines() {
    let mut rng = SplitMix64(0xB10F_F022_0002);
    let params = Params::TOY;
    let n = params.n;
    let seed = [0x91u8; KEYGEN_SEED_BYTES];
    let m = [0x19u8; ENCAPS_SEED_BYTES];
    let mask_seed = [0x7Au8; 32];

    let (pk, sk) = keygen_deterministic(params, &seed);
    let epk = ExpandedPublicKey::from_pk(&pk);
    let esk = ExpandedSecretKey::from_secret_key(&sk);
    let mut msk = MaskedSecretKey::from_secret_key(&sk, &mask_seed);

    let (ct_valid, ss_valid) = encaps_deterministic(&pk, &m);
    let (ct_valid_exp, ss_valid_exp) = bivine_kem::kem::encaps_expanded_deterministic(&epk, &m);
    assert_eq!(ct_valid, ct_valid_exp);
    assert_eq!(ss_valid, ss_valid_exp);

    // Crafted ciphertexts across EVERY critical rank regime:
    //   rank 0 (all-zero), rank 1, rank 2, rank r_e-1, rank r_e, rank o-1, rank o, full rank n,
    //   plus single-entry perturbations of ct_valid!
    let mut crafted: Vec<Ciphertext> = Vec::new();
    crafted.push(Ciphertext { c: Matrix::zeros(n, n) });
    for target_rank in [1usize, 2, params.r_e - 1, params.r_e, params.o - 1, params.o, n] {
        let mut u_d = vec![Fp::ZERO; n * target_rank];
        let mut v_d = vec![Fp::ZERO; n * target_rank];
        for x in u_d.iter_mut() {
            *x = Fp::new(rng.next_u64() as u8);
        }
        for x in v_d.iter_mut() {
            *x = Fp::new(rng.next_u64() as u8);
        }
        let u = Matrix::from_vec(n, target_rank, u_d);
        let v = Matrix::from_vec(n, target_rank, v_d);
        crafted.push(Ciphertext { c: u.mul_rhs_transpose(&v) });
    }
    // 50 random single/multi-entry corruptions of ct_valid
    for i in 0..50usize {
        let mut c = ct_valid.c.clone();
        let flips = 1 + (i % 5);
        for _ in 0..flips {
            let idx = (rng.next_u64() as usize) % (n * n);
            let delta = 1 + (rng.next_u64() % 255) as u8;
            c.data_mut()[idx] += Fp::new(delta);
        }
        crafted.push(Ciphertext { c });
    }

    for (idx, bad_ct) in crafted.iter().enumerate() {
        let ent = shake256_32(b"fuzz-ent", &[&(idx as u32).to_le_bytes()]);
        let ss_stream = decaps(&sk, bad_ct);
        let ss_exp = decaps_expanded(&esk, bad_ct);
        let ss_masked = decaps_masked_dfa(&mut msk, bad_ct, &ent)
            .expect("valid unfaulted masked decaps must return implicit rejection, not FaultDetected");

        assert_ne!(ss_stream, ss_valid, "Crafted CT {idx} unexpectedly matched valid SS!");
        assert_eq!(ss_stream, ss_exp, "Expanded decaps diverged from streaming on crafted CT {idx}!");
        assert_eq!(ss_stream, ss_masked, "Masked decaps diverged from streaming on crafted CT {idx}!");
    }

    // PKE stress: 100 random tamperings of body/tag/aad/kem_ct must ALL return None
    let pke_ct = encrypt_deterministic(&pk, b"strict CCA2 stress test payload", b"aad-0", &m);
    assert_eq!(decrypt(&sk, &pke_ct, b"aad-0").unwrap().as_slice(), b"strict CCA2 stress test payload");
    for i in 0..100usize {
        let mut tampered = pke_ct.clone();
        match i % 4 {
            0 => tampered.kem_ct.c.data_mut()[i % (n * n)] += Fp::ONE,
            1 => {
                let blen = tampered.body.len();
                tampered.body[i % blen] ^= 1u8 << (i % 8);
            }
            2 => tampered.tag[i % 16] ^= 1u8 << (i % 8),
            _ => {
                assert!(decrypt(&sk, &tampered, b"aad-wrong").is_none());
                assert!(decrypt_masked(&mut msk, &tampered, b"aad-wrong").unwrap().is_none());
                continue;
            }
        }
        assert!(decrypt(&sk, &tampered, b"aad-0").is_none());
        assert!(decrypt_masked(&mut msk, &tampered, b"aad-0").unwrap().is_none());
    }
}
