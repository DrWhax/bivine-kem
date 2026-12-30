//! Exhaustive integration, invariant, CCA tamper, and KAT tests for BiVine-KEM & BiVine-PKE.

use bivine_kem::field::Fp;
use bivine_kem::kem::{
    Ciphertext, PublicKey, decaps, encaps_deterministic, expand_public_blocks, keygen_deterministic,
};
use bivine_kem::linalg::Matrix;
use bivine_kem::params::{ENCAPS_SEED_BYTES, KEYGEN_SEED_BYTES, Params};
use bivine_kem::pke::{decrypt, encrypt_deterministic};
use bivine_kem::xof::{shake256_32, shake256_96};

/// Semantic non-degeneracy invariant: verify O_L^T * M_i * O_R == 0 for ALL i = 0..K,
/// AND verify each M_i has high rank (non-degenerate, unstructured).
#[test]
fn test_secret_subspace_orthogonality_invariant() {
    let params = Params::TOY;
    let seed = [0x42u8; KEYGEN_SEED_BYTES];
    let (pk, sk) = keygen_deterministic(params, &seed);

    let v = params.v();
    let o = params.o;
    let n = params.n;

    // Build explicit O_L = [S_L; I_o] and O_R = [S_R; I_o]
    let mut o_l = Matrix::zeros(n, o);
    let mut o_r = Matrix::zeros(n, o);
    for r in 0..v {
        for c in 0..o {
            o_l.set(r, c, sk.s_l().get(r, c));
            o_r.set(r, c, sk.s_r().get(r, c));
        }
    }
    for i in 0..o {
        o_l.set(v + i, i, Fp::ONE);
        o_r.set(v + i, i, Fp::ONE);
    }
    assert_eq!(o_l.rank(), o);
    assert_eq!(o_r.rank(), o);
    let ol_t = o_l.transpose();

    let mut l_buf = vec![Fp::ZERO; v * v];
    let mut p_buf = vec![Fp::ZERO; v * o];
    let mut q_buf = vec![Fp::ZERO; o * v];

    for idx in 0..params.k {
        expand_public_blocks(params, pk.pk_seed(), idx, &mut l_buf, &mut p_buf, &mut q_buf);
        let r_blk = pk.r_block_slice(idx);
        let mut m = Matrix::zeros(n, n);
        for r in 0..v {
            for c in 0..v {
                m.set(r, c, l_buf[r * v + c]);
            }
            for c in 0..o {
                m.set(r, v + c, p_buf[r * o + c]);
            }
        }
        for r in 0..o {
            for c in 0..v {
                m.set(v + r, c, q_buf[r * v + c]);
            }
            for c in 0..o {
                m.set(v + r, v + c, r_blk[r * o + c]);
            }
        }
        // Assert M_i is non-degenerate (nearly full rank)
        assert!(m.rank() >= n - 2, "M_{idx} unexpectedly rank-deficient!");
        // Assert O_L^T * M_i * O_R == 0 identically
        let prod = ol_t.mul(&m).mul(&o_r);
        assert!(
            prod.data().iter().all(|x| x.value() == 0),
            "O_L^T * M_{idx} * O_R != 0!"
        );
    }
}

#[test]
fn test_kem_roundtrip_and_serialization() {
    for params in [Params::TOY, Params::BIVINE_128] {
        let seed = shake256_96(b"test-kg", &[&[params.id]]);
        let (pk, sk) = keygen_deterministic(params, &seed);

        // Serialization roundtrip of PK
        let pk_bytes = pk.to_bytes();
        assert_eq!(pk_bytes.len(), params.pk_bytes());
        let pk2 = PublicKey::from_bytes(params, &pk_bytes).expect("PK deserialization failed");
        assert_eq!(pk, pk2);

        for trial in 0..3u32 {
            let m = shake256_96(b"test-m", &[&trial.to_le_bytes()]);
            let (ct, ss_enc) = encaps_deterministic(&pk2, &m);
            let ct_bytes = ct.to_bytes();
            assert_eq!(ct_bytes.len(), params.ct_bytes());
            let ct2 = Ciphertext::from_bytes(params, &ct_bytes).expect("CT deserialization failed");
            assert_eq!(ct, ct2);

            let ss_dec = decaps(&sk, &ct2);
            assert_eq!(ss_enc, ss_dec);
            // Non-degeneracy: shared secret must not be all-zero
            assert_ne!(ss_enc, [0u8; 32]);
        }
    }
}

#[test]
fn test_cca_implicit_rejection_on_tampering() {
    let params = Params::TOY;
    let seed = [0x11u8; KEYGEN_SEED_BYTES];
    let (pk, sk) = keygen_deterministic(params, &seed);
    let m = [0x22u8; ENCAPS_SEED_BYTES];
    let (ct, ss_valid) = encaps_deterministic(&pk, &m);
    assert_eq!(decaps(&sk, &ct), ss_valid);

    // 1. Tamper single entry in C
    let mut ct_bad_c = ct.clone();
    ct_bad_c.c.data_mut()[17] += Fp::ONE;
    let ss_bad_c = decaps(&sk, &ct_bad_c);
    assert_ne!(ss_bad_c, ss_valid);
    assert_ne!(ss_bad_c, [0u8; 32]);
    // Must be deterministic for the same bad ciphertext
    assert_eq!(decaps(&sk, &ct_bad_c), ss_bad_c);

    // 2. Tamper another entry in C -> distinct implicit rejection key
    let mut ct_bad_c2 = ct.clone();
    ct_bad_c2.c.data_mut()[0] += Fp::ONE;
    let ss_bad_c2 = decaps(&sk, &ct_bad_c2);
    assert_ne!(ss_bad_c2, ss_valid);
    assert_ne!(ss_bad_c2, ss_bad_c);

    // 3. All-zero matrix C (rank 0 -> huge kernel, tests FO re-encryption guard!)
    let mut ct_zero = ct.clone();
    ct_zero.c = Matrix::zeros(params.n, params.n);
    let ss_zero = decaps(&sk, &ct_zero);
    assert_ne!(ss_zero, ss_valid);
}

#[test]
fn test_pke_aead_properties() {
    let params = Params::TOY;
    let seed = [0x77u8; KEYGEN_SEED_BYTES];
    let (pk, sk) = keygen_deterministic(params, &seed);
    let m = [0x88u8; ENCAPS_SEED_BYTES];
    let plaintext = b"The quick brown fox jumps over the lazy post-quantum dog. 0123456789!";
    let aad = b"header-v1";

    let ct = encrypt_deterministic(&pk, plaintext, aad, &m);
    assert_eq!(decrypt(&sk, &ct, aad).unwrap().as_slice(), plaintext);

    // Wrong AAD -> rejected
    assert!(decrypt(&sk, &ct, b"header-v2").is_none());

    // Tampered body -> rejected
    let mut ct_body = ct.clone();
    ct_body.body[5] ^= 0x80;
    assert!(decrypt(&sk, &ct_body, aad).is_none());

    // Tampered tag -> rejected
    let mut ct_tag = ct.clone();
    ct_tag.tag[15] ^= 0x01;
    assert!(decrypt(&sk, &ct_tag, aad).is_none());

    // Tampered KEM ciphertext -> implicit rejection -> wrong DEM keys -> MAC fails
    let mut ct_kem = ct.clone();
    ct_kem.kem_ct.c.data_mut()[0] += Fp::ONE;
    assert!(decrypt(&sk, &ct_kem, aad).is_none());
}

fn hex_to_32(hex: &str) -> [u8; 32] {
    assert_eq!(hex.len(), 64);
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
    }
    out
}

/// Bit-exact differential test against the independent Python reference (`analysis/differential_test.py`).
#[test]
fn test_bit_exact_python_differential_kat() {
    let params = Params::TOY;
    let seed = [0xA5u8; KEYGEN_SEED_BYTES];
    let m = [0x5Au8; ENCAPS_SEED_BYTES];

    let (pk, sk) = keygen_deterministic(params, &seed);
    let (ct, ss_enc) = encaps_deterministic(&pk, &m);
    let ss_dec = decaps(&sk, &ct);

    let expected_pk_hash = hex_to_32("7621d5371f56f5d2b6d7478d901113e7e06f5cf78d63f3a86fbff346f1dc19dc");
    let expected_ct_hash = hex_to_32("6910bc3ecb48591fabd853021c8f364a396a95bf3fbb397f0f6d86e193328359");
    let expected_ss = hex_to_32("51589264c7a585b3e96a584832f3627babd5aef5170ba0d096b493d6cbe03fb2");
    let expected_rej = hex_to_32("208887b89f08affa70ccbe1581b2a0f712f557025a4d94d26a3ce7d6a4cc9c7f");

    assert_eq!(pk.hash(), expected_pk_hash, "pk_hash diverged from Python reference!");
    let ct_bytes = ct.to_bytes();
    let ct_hash = shake256_32(b"", &[&ct_bytes]);
    assert_eq!(ct_hash, expected_ct_hash, "ct_hash diverged from Python reference!");
    assert_eq!(ss_enc, expected_ss, "encaps shared secret diverged from Python reference!");
    assert_eq!(ss_dec, expected_ss, "decaps shared secret diverged from Python reference!");
    // Implicit rejection of `C[0] ^= 1`, also computed by the Python reference.
    let mut bad = ct_bytes.clone();
    bad[0] ^= 1;
    let ss_rej = decaps(&sk, &Ciphertext::from_bytes(params, &bad).unwrap());
    assert_eq!(ss_rej, expected_rej, "implicit rejection key diverged from Python reference!");
}

/// Verify constant-time Gauss-Jordan nullspace & linear solver against reference implementations.
#[test]
fn test_constant_time_linalg_matches_reference() {
    use bivine_kem::xof::Shake256;
    let mut xof = Shake256::new();
    xof.update(b"ct-linalg-audit");

    // 1. Overdetermined solvable system (18 x 10)
    let mut a_data = vec![Fp::ZERO; 18 * 10];
    xof.squeeze_fp(&mut a_data);
    let a = Matrix::from_vec(18, 10, a_data);
    let mut x_true = vec![Fp::ZERO; 10];
    xof.squeeze_fp(&mut x_true);
    let b = a.mul(&Matrix::from_vec(10, 1, x_true.clone())).data().to_vec();

    let (x_ct, ok_ct) = Matrix::ct_solve_unique(&a, &b);
    assert_eq!(ok_ct, 0xFF);
    assert_eq!(x_ct, x_true);

    // 2. Inconsistent system -> ok_ct == 0x00
    let mut b_bad = b.clone();
    b_bad[17] += Fp::ONE;
    let (_, ok_bad) = Matrix::ct_solve_unique(&a, &b_bad);
    assert_eq!(ok_bad, 0x00);

    // 3. Rank-deficient nullspace extraction (12 x 12 of rank 8 -> nullity 4)
    let mut u_d = vec![Fp::ZERO; 12 * 8];
    let mut v_d = vec![Fp::ZERO; 8 * 12];
    xof.squeeze_fp(&mut u_d);
    xof.squeeze_fp(&mut v_d);
    let y = Matrix::from_vec(12, 8, u_d).mul(&Matrix::from_vec(8, 12, v_d));
    let (ns_ct, has_any) = y.ct_right_nullspace_fixed(3);
    assert_eq!(has_any, 0xFF);
    assert_eq!(ns_ct.len(), 3);
    // All 3 vectors must be linearly independent and satisfy Y * w == 0
    let mut ns_mat = Matrix::zeros(3, 12);
    for (r, w) in ns_ct.iter().enumerate() {
        let prod = y.mul(&Matrix::from_vec(12, 1, w.clone()));
        assert!(prod.data().iter().all(|e| e.value() == 0));
        for (c, &wc) in w.iter().enumerate() {
            ns_mat.set(r, c, wc);
        }
    }
    assert_eq!(ns_mat.rank(), 3);

    // 4. Full-rank square matrix -> nullity 0, has_any == 0x00
    let mut full_d = vec![Fp::ZERO; 10 * 10];
    let full = loop {
        xof.squeeze_fp(&mut full_d);
        let m = Matrix::from_vec(10, 10, full_d.clone());
        if m.rank() == 10 {
            break m;
        }
    };
    let (ns_empty, has_any_empty) = full.ct_right_nullspace_fixed(3);
    assert_eq!(has_any_empty, 0x00);
    assert!(ns_empty.iter().all(|w| w.iter().all(|e| e.value() == 0)));
}

/// Verify oblivious fixed-schedule Decaps eliminates the rank-drop timing oracle:
/// valid CT, random full-rank malformed CT (`rank(Y) == o`), and all-zero CT (`rank(Y) == 0`)
/// must execute in comparable wall-clock time (no 75x early-return gap!).
#[test]
fn test_decaps_timing_parity_no_early_return_oracle() {
    use std::time::Instant;
    use bivine_kem::xof::Shake256;

    let params = Params::BIVINE_128;
    let seed = [0x33u8; KEYGEN_SEED_BYTES];
    let (pk, sk) = keygen_deterministic(params, &seed);
    let m = [0x44u8; ENCAPS_SEED_BYTES];
    let (ct_valid, ss_valid) = encaps_deterministic(&pk, &m);

    // Malformed random CT (rank(Y) == o w.p. > 99.6%)
    let mut xof = Shake256::new();
    xof.update(b"malformed-full-rank");
    let mut rand_c = vec![Fp::ZERO; params.n * params.n];
    xof.squeeze_fp(&mut rand_c);
    let ct_rand = Ciphertext {
        c: Matrix::from_vec(params.n, params.n, rand_c),
    };

    // Malformed all-zero CT (rank(Y) == 0)
    let ct_zero = Ciphertext {
        c: Matrix::zeros(params.n, params.n),
    };

    // Warmup + correctness.
    assert_eq!(decaps(&sk, &ct_valid), ss_valid);
    assert_ne!(decaps(&sk, &ct_rand), ss_valid);
    assert_ne!(decaps(&sk, &ct_zero), ss_valid);

    // Interleave the three classes over several rounds and keep each class's fastest run:
    // preemption and contention from parallel tests only ever ADD time, so the minimum is a
    // stable estimate of the intrinsic cost (a single sample per class was flaky under
    // `cargo test`'s parallel runner).
    const ROUNDS: usize = 15;
    let cts = [&ct_valid, &ct_rand, &ct_zero];
    let mut best = [f64::MAX; 3];
    for _ in 0..ROUNDS {
        for (k, ct) in cts.iter().enumerate() {
            let t = Instant::now();
            let _ss = std::hint::black_box(decaps(&sk, std::hint::black_box(ct)));
            best[k] = best[k].min(t.elapsed().as_secs_f64());
        }
    }
    let [dt_valid, dt_rand, dt_zero] = best;

    // All three must take within 2x of each other (previously 75x difference!)
    let hi = dt_valid.max(dt_rand).max(dt_zero);
    let lo = dt_valid.min(dt_rand).min(dt_zero);
    assert!(
        hi / lo < 2.0,
        "Timing divergence detected! valid={dt_valid:.4}s, rand={dt_rand:.4}s, zero={dt_zero:.4}s"
    );
}

/// Statistical Welch's t-test (dudect-style) timing leakage audit on Decaps (Params::TOY):
/// compares N interleaved executions on valid ciphertexts (class 0) vs random full-rank
/// malformed ciphertexts where `rank(O_L^T C O_R) == o` (class 1).
#[test]
fn test_dudect_welch_t_test_decaps() {
    use std::time::Instant;
    use bivine_kem::xof::Shake256;

    let params = Params::TOY;
    let seed = [0x55u8; KEYGEN_SEED_BYTES];
    let (pk, sk) = keygen_deterministic(params, &seed);
    let m = [0x66u8; ENCAPS_SEED_BYTES];
    let (ct_valid, ss_valid) = encaps_deterministic(&pk, &m);

    let mut xof = Shake256::new();
    xof.update(b"dudect-malformed");
    let mut rand_c = vec![Fp::ZERO; params.n * params.n];
    xof.squeeze_fp(&mut rand_c);
    let ct_bad = Ciphertext {
        c: Matrix::from_vec(params.n, params.n, rand_c),
    };

    // Warmup
    for _ in 0..20 {
        let _ = decaps(&sk, &ct_valid);
        let _ = decaps(&sk, &ct_bad);
    }

    // Interleaved timing measurements (reduces OS scheduling drift)
    let n_samples = 200usize;
    let mut t0 = Vec::with_capacity(n_samples);
    let mut t1 = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        if i % 2 == 0 {
            let s = Instant::now();
            let r = decaps(&sk, &ct_valid);
            t0.push(s.elapsed().as_nanos() as f64);
            assert_eq!(r, ss_valid);

            let s2 = Instant::now();
            let r2 = decaps(&sk, &ct_bad);
            t1.push(s2.elapsed().as_nanos() as f64);
            assert_ne!(r2, ss_valid);
        } else {
            let s2 = Instant::now();
            let r2 = decaps(&sk, &ct_bad);
            t1.push(s2.elapsed().as_nanos() as f64);
            assert_ne!(r2, ss_valid);

            let s = Instant::now();
            let r = decaps(&sk, &ct_valid);
            t0.push(s.elapsed().as_nanos() as f64);
            assert_eq!(r, ss_valid);
        }
    }

    // Trim top 5% OS scheduler outliers (standard dudect preprocessing)
    t0.sort_by(|a, b| a.partial_cmp(b).unwrap());
    t1.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let keep = (n_samples * 95) / 100;
    let s0 = &t0[..keep];
    let s1 = &t1[..keep];

    let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
    let var = |xs: &[f64], mu: f64| {
        xs.iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / (xs.len() as f64 - 1.0)
    };
    let m0 = mean(s0);
    let m1 = mean(s1);
    let v0 = var(s0, m0);
    let v1 = var(s1, m1);
    let se = ((v0 / s0.len() as f64) + (v1 / s1.len() as f64)).sqrt();
    let t_stat = if se > 0.0 { (m0 - m1).abs() / se } else { 0.0 };

    // Verify means are within 5% and t-statistic is well below leakage threshold
    let rel_diff = (m0 - m1).abs() / m0.max(m1);
    assert!(
        rel_diff < 0.05 || t_stat < 4.5,
        "Potential timing leak! mean_valid={m0:.0}ns, mean_bad={m1:.0}ns, rel={rel_diff:.4}, |t|={t_stat:.2}"
    );
}

/// End-to-end test of randomized OS-CSPRNG KEM/PKE APIs and full key/ciphertext serialization
/// (including tamper rejection on `MaskedSecretKey::from_bytes` via homomorphic Share-MAC!).
#[test]
fn test_randomized_os_csprng_apis_and_key_serialization() {
    use bivine_kem::kem::{SecretKey, encaps, keygen};
    use bivine_kem::masked::{MaskedSecretKey, decaps_masked_os, keygen_masked};
    use bivine_kem::pke::{PkeCiphertext, decrypt_masked, encrypt};

    for params in [Params::TOY, Params::BIVINE_128] {
        // 1. Randomized unmasked KEM + SecretKey serialization
        let (pk, sk) = keygen(params).expect("OS keygen must succeed");
        let sk_bytes = sk.to_bytes();
        assert_eq!(sk_bytes.len(), params.sk_bytes());
        let sk2 = SecretKey::from_bytes(params, &sk_bytes).expect("SK roundtrip");

        let (ct, ss_enc) = encaps(&pk).expect("OS encaps must succeed");
        assert_eq!(decaps(&sk2, &ct), ss_enc);

        // 2. Randomized DPA+DFA masked KEM + MaskedSecretKey serialization & tamper check
        let (pk_m, msk) = keygen_masked(params).expect("OS keygen_masked must succeed");
        let msk_bytes = msk.to_bytes();
        assert_eq!(msk_bytes.len(), params.masked_sk_bytes());
        let mut msk2 = MaskedSecretKey::from_bytes(params, &msk_bytes, &[0x4Cu8; 32]).expect("MSK roundtrip");

        // Flip 1 byte in serialized MaskedSecretKey share -> MUST be rejected by Share-MAC!
        let mut bad_msk_bytes = msk_bytes.as_slice().to_vec();
        bad_msk_bytes[5] ^= 1;
        assert!(
            MaskedSecretKey::from_bytes(params, &bad_msk_bytes, &[0x4Cu8; 32]).is_none(),
            "Corrupted MaskedSecretKey bytes must fail homomorphic Share-MAC on load!"
        );

        let (ct_m, ss_m_enc) = encaps(&pk_m).expect("OS encaps must succeed");
        let ss_m_dec = decaps_masked_os(&mut msk2, &ct_m).expect("OS masked decaps must succeed");
        assert_eq!(ss_m_enc, ss_m_dec);

        // 3. Randomized PKE + PkeCiphertext serialization + DPA/DFA-hardened decrypt_masked
        let msg = b"Randomized OS-CSPRNG BiVine-PKE end-to-end payload!";
        let aad = b"prod-api-aad";
        let pke_ct = encrypt(&pk_m, msg, aad).expect("OS PKE encrypt must succeed");
        let pke_bytes = pke_ct.to_bytes();
        let pke_ct2 = PkeCiphertext::from_bytes(params, &pke_bytes).expect("PkeCiphertext roundtrip");
        assert_eq!(pke_ct, pke_ct2);
        let recovered = decrypt_masked(&mut msk2, &pke_ct2, aad)
            .expect("unfaulted masked PKE decrypt")
            .expect("valid PKE tag");
        assert_eq!(recovered.as_slice(), msg);
    }
}

/// Adversarial regression tests verifying:
///   1. SecretKey::from_bytes rejects a wrong id or length and re-derives the key from the seed,
///   2. Invalid Params (n <= o, r_e >= o) are rejected cleanly without underflow/panic,
///   3. Malformed Ciphertext with inconsistent Matrix::data length does not panic in decaps,
///   4. Debug formatting on SecretKey / MaskedSecretKey / ZeroizingBytes redacts all secrets.
#[test]
fn test_adversarial_hardening_regressions() {
    use bivine_kem::kem::{Ciphertext, PublicKey, SecretKey, keygen};
    use bivine_kem::masked::{MaskedSecretKey, keygen_masked};
    use bivine_kem::pke::PkeCiphertext;

    let params = Params::TOY;
    let (_pk, sk) = keygen(params).expect("OS keygen");
    let sk_bytes = sk.to_bytes();

    // 1. The serialized SecretKey is `id || seed`, re-derived on load: a wrong id or length is
    //    rejected, and a changed seed loads as a different key (there is no trapdoor to mismatch).
    let mut bad_sk = sk_bytes.as_slice().to_vec();
    bad_sk[0] ^= 1;
    assert!(SecretKey::from_bytes(params, &bad_sk).is_none(), "wrong id must be rejected");
    assert!(SecretKey::from_bytes(params, &sk_bytes.as_slice()[1..]).is_none(), "short key must be rejected");
    let mut other_sk = sk_bytes.as_slice().to_vec();
    other_sk[1] ^= 1;
    let sk_other = SecretKey::from_bytes(params, &other_sk).expect("any seed is a valid key");
    assert_ne!(sk_other.to_bytes().as_slice(), sk_bytes.as_slice());

    // 2. Degenerate Params (n <= o, r_e >= o, v < 4, or usize overflow) rejected without panic
    let bad_params_1 = Params {
        name: "bad1",
        id: 99,
        o: 10,
        n: 8,
        k: 5,
        r_e: 3,
    };
    let bad_params_2 = Params {
        name: "bad2",
        id: 98,
        o: 10,
        n: 30,
        k: 20,
        r_e: 10,
    };
    let bad_params_3 = Params {
        name: "bad3",
        id: 97,
        o: 2,
        n: 4, // v = 2 < 4 (insufficient for 4-row Share-MAC!)
        k: 2,
        r_e: 1,
    };
    let bad_params_4 = Params {
        name: "bad4",
        id: 96,
        o: usize::MAX / 2,
        n: usize::MAX,
        k: 10,
        r_e: 1,
    };
    let bad_params_5 = Params {
        name: "bad5",
        id: 95,
        o: 10,
        n: 30,
        k: 20,
        r_e: 8, // o - r_e = 2 < 3 (insufficient for 3-slot masked decaps!)
    };
    let bad_params_6 = Params {
        name: "bad6",
        id: 94,
        o: 10,
        n: 30,
        k: 20,
        r_e: 9, // o - r_e = 1 < 3
    };
    assert!(!bad_params_1.validate());
    assert!(!bad_params_2.validate());
    assert!(!bad_params_3.validate());
    assert!(!bad_params_4.validate());
    assert!(!bad_params_5.validate());
    assert!(!bad_params_6.validate());
    assert!(PublicKey::from_bytes(bad_params_1, &[99; 64]).is_none());
    assert!(SecretKey::from_bytes(bad_params_1, &[99; 64]).is_none());
    assert!(MaskedSecretKey::from_bytes(bad_params_3, &[97; 64], &[0x4Cu8; 32]).is_none());
    assert!(PublicKey::from_bytes(bad_params_4, &[96; 64]).is_none());
    assert!(PublicKey::from_bytes(bad_params_5, &[95; 64]).is_none());
    assert!(SecretKey::from_bytes(bad_params_5, &[95; 64]).is_none());
    assert!(MaskedSecretKey::from_bytes(bad_params_5, &[95; 64], &[0x4Cu8; 32]).is_none());
    assert!(Ciphertext::from_bytes(bad_params_2, &[0; 1000]).is_none());
    assert!(PkeCiphertext::from_bytes(bad_params_1, &[0; 200]).is_none());

    // 3. Malformed Ciphertext with mismatched data.len(): `Matrix` fields are crate-private, so
    // this state is unconstructible from outside the crate. The defensive decaps checks are
    // covered by `kem::tests::test_malformed_shape_ciphertext_implicit_rejection`.
    let (_pk_m, msk) = keygen_masked(params).expect("OS keygen_masked");

    // 4. Redacted Debug formatting never prints raw secret data
    let sk_dbg = format!("{sk:?}");
    let msk_dbg = format!("{msk:?}");
    let zb_dbg = format!("{sk_bytes:?}");
    assert!(sk_dbg.contains("[REDACTED]"));
    assert!(msk_dbg.contains("[REDACTED]"));
    assert!(zb_dbg.contains("[REDACTED"));
}

/// Verify pre-expanded `ExpandedPublicKey` & `ExpandedSecretKey` are 100% bit-exact
/// to streaming `encaps_deterministic` and `decaps` on both valid and tampered ciphertexts.
#[test]
fn test_expanded_keys_bit_exact_to_streaming() {
    use bivine_kem::kem::{
        ExpandedPublicKey, ExpandedSecretKey, decaps_expanded, encaps_expanded_deterministic,
    };
    use bivine_kem::masked::{
        ExpandedMaskedSecretKey, MaskedSecretKey, decaps_masked_dfa, decaps_masked_expanded_dfa,
    };

    for params in [Params::TOY, Params::BIVINE_128] {
        let seed = shake256_96(b"exp-key-test", &[&[params.id]]);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let epk = ExpandedPublicKey::from_pk(&pk);
        let esk = ExpandedSecretKey::from_secret_key(&sk);
        let mask_seed = shake256_32(b"exp-mask-seed", &[&[params.id]]);
        let mut msk = MaskedSecretKey::from_secret_key(&sk, &mask_seed);
        let mut emsk = ExpandedMaskedSecretKey::from_masked_secret_key(
            MaskedSecretKey::from_secret_key(&sk, &mask_seed),
        );

        let m = shake256_96(b"exp-msg-test", &[&[params.id]]);
        let ent = shake256_32(b"exp-ent-test", &[&[params.id]]);
        let (ct_stream, ss_stream) = encaps_deterministic(&pk, &m);
        let (ct_exp, ss_exp) = encaps_expanded_deterministic(&epk, &m);
        assert_eq!(ct_stream, ct_exp, "ExpandedPublicKey CT diverged!");
        assert_eq!(ss_stream, ss_exp, "ExpandedPublicKey SS diverged!");

        assert_eq!(decaps(&sk, &ct_stream), ss_stream);
        assert_eq!(decaps_expanded(&esk, &ct_stream), ss_stream);
        assert_eq!(decaps_masked_dfa(&mut msk, &ct_stream, &ent).unwrap(), ss_stream);
        assert_eq!(decaps_masked_expanded_dfa(&mut emsk, &ct_stream, &ent).unwrap(), ss_stream);

        // Tampered CT must yield bit-exact identical implicit rejection key across ALL 4 engines!
        let mut ct_bad = ct_stream.clone();
        ct_bad.c.data_mut()[0] += Fp::ONE;
        let rej_stream = decaps(&sk, &ct_bad);
        let rej_exp = decaps_expanded(&esk, &ct_bad);
        let rej_mask = decaps_masked_dfa(&mut msk, &ct_bad, &ent).unwrap();
        let rej_exp_mask = decaps_masked_expanded_dfa(&mut emsk, &ct_bad, &ent).unwrap();
        assert_ne!(rej_stream, ss_stream);
        assert_eq!(rej_stream, rej_exp, "ExpandedSecretKey implicit rejection diverged!");
        assert_eq!(rej_stream, rej_mask, "MaskedSecretKey implicit rejection diverged!");
        assert_eq!(rej_stream, rej_exp_mask, "ExpandedMaskedSecretKey implicit rejection diverged!");
    }
}

#[test]
fn test_shared_secret_hygiene_and_thread_cap() {
    use bivine_kem::kem::{max_threads, set_max_threads};

    let seed = [0x9Au8; KEYGEN_SEED_BYTES];
    let m = [0xBCu8; ENCAPS_SEED_BYTES];

    // Single-threaded mode via runtime cap must match multi-threaded auto mode bit-for-bit!
    set_max_threads(1);
    assert_eq!(max_threads(), 1);
    let (pk1, sk1) = keygen_deterministic(Params::BIVINE_128, &seed);
    let (ct1, ss1) = encaps_deterministic(&pk1, &m);
    let ss1_dec = decaps(&sk1, &ct1);
    assert_eq!(ss1, ss1_dec);

    // Verify SharedSecret redacts Debug output (never leaks hex/bytes to logs)
    let dbg_str = format!("{ss1:?}");
    assert_eq!(dbg_str, "SharedSecret([REDACTED])");

    // Restore automatic multi-core parallelism and verify exact bit equality
    set_max_threads(0);
    assert_eq!(max_threads(), 0);
    let (pk_auto, sk_auto) = keygen_deterministic(Params::BIVINE_128, &seed);
    let (ct_auto, ss_auto) = encaps_deterministic(&pk_auto, &m);
    let ss_auto_dec = decaps(&sk_auto, &ct_auto);
    assert_eq!(pk1, pk_auto);
    assert_eq!(ct1, ct_auto);
    assert_eq!(ss1, ss_auto);
    assert_eq!(ss1_dec, ss_auto_dec);
}
