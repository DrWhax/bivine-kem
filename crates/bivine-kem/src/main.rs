//! Benchmark, phase profiler, and high-sample `dudect` CLI for BiVine-KEM and BiVine-PKE.

use std::env;
use std::hint::black_box;
use std::time::Instant;

use bivine_kem::baremetal;
use bivine_kem::field::Fp;
use bivine_kem::kem::{
    Ciphertext, ExpandedPublicKey, ExpandedSecretKey, decaps, decaps_expanded,
    encaps_deterministic, encaps_expanded_deterministic, expand_public_blocks,
    expand_public_blocks_x2, keygen_deterministic,
};
use bivine_kem::masked::{
    ExpandedMaskedSecretKey, MaskedSecretKey, MaskedSecretKey5, decaps_masked, decaps_masked_dfa,
    decaps_masked_expanded, decaps_masked_expanded_dfa,
};
use bivine_kem::params::Params;
use bivine_kem::pke::{decrypt, encrypt_deterministic};
use bivine_kem::xof::{shake256_32, shake256_96};

fn bench_params(params: Params, iters: usize) {
    let seed = shake256_96(b"bench-seed", &[&[params.id]]);

    // Warmup
    let (pk, sk) = keygen_deterministic(params, &seed);

    let t0 = Instant::now();
    let (pk2, _sk2) = keygen_deterministic(params, &seed);
    let kg_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(pk, pk2);

    // Measure pure single-pass 2-way XOF expansion cost for phase profiling
    let v = params.v();
    let o = params.o;
    let mut l0 = vec![Fp::ZERO; v * v];
    let mut p0 = vec![Fp::ZERO; v * o];
    let mut q0 = vec![Fp::ZERO; o * v];
    let mut l1 = vec![Fp::ZERO; v * v];
    let mut p1 = vec![Fp::ZERO; v * o];
    let mut q1 = vec![Fp::ZERO; o * v];
    let tx = Instant::now();
    let mut idx = 0;
    while idx + 1 < params.k {
        expand_public_blocks_x2(
            params, pk.pk_seed(), idx, idx + 1, &mut l0, &mut p0, &mut q0, &mut l1, &mut p1, &mut q1,
        );
        idx += 2;
    }
    if idx < params.k {
        expand_public_blocks(params, pk.pk_seed(), idx, &mut l0, &mut p0, &mut q0);
    }
    let xof_1pass_ms = tx.elapsed().as_secs_f64() * 1000.0;
    black_box((&l0, &p0, &q0, &l1, &p1, &q1));

    let init_mask = shake256_32(b"bench-mask", &[&[params.id]]);
    let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);
    let mut emsk = ExpandedMaskedSecretKey::from_masked_secret_key(
        MaskedSecretKey::from_secret_key(&sk, &init_mask),
    );
    let mut msk5 = MaskedSecretKey5::from_secret_key(&sk, &init_mask);

    let t_exp = Instant::now();
    let epk = ExpandedPublicKey::from_pk(&pk);
    let _exp_ms = t_exp.elapsed().as_secs_f64() * 1000.0;
    let esk = ExpandedSecretKey::from_secret_key(&sk);

    // Bare-metal (no_std, no allocation, one core) expanded key and scratch.
    let mut bm_esk = vec![0u8; params.expanded_sk_bytes()];
    let mut bm_kg_fp = vec![Fp::ZERO; baremetal::keygen_scratch_fp_len(params)];
    let bm_vsk = baremetal::expand_sk_baremetal(params, sk.to_bytes().as_slice(), &mut bm_esk, &mut bm_kg_fp)
        .expect("bare-metal key expansion");
    let mut bm_fp = vec![Fp::ZERO; baremetal::decaps_scratch_fp_len(params)];
    let mut bm_u8 = vec![0u8; baremetal::decaps_scratch_u8_len(params)];

    let mut enc_total = 0.0;
    let mut dec_total = 0.0;
    let mut exp_enc_total = 0.0;
    let mut exp_dec_total = 0.0;
    let mut mdec_total = 0.0;
    let mut exp_mdec_total = 0.0;
    let mut mdec5_total = 0.0;
    let mut bm_dec_total = 0.0;
    for i in 0..iters {
        let m = shake256_96(b"bench-m", &[&(i as u32).to_le_bytes()]);
        let te = Instant::now();
        let (ct, ss_enc) = encaps_deterministic(&pk, &m);
        enc_total += te.elapsed().as_secs_f64() * 1000.0;

        let tee = Instant::now();
        let (ct_exp, ss_exp_enc) = encaps_expanded_deterministic(&epk, &m);
        exp_enc_total += tee.elapsed().as_secs_f64() * 1000.0;

        let td = Instant::now();
        let ss_dec = decaps(&sk, &ct);
        dec_total += td.elapsed().as_secs_f64() * 1000.0;

        let ted = Instant::now();
        let ss_exp_dec = decaps_expanded(&esk, &ct);
        exp_dec_total += ted.elapsed().as_secs_f64() * 1000.0;

        let ent = shake256_32(b"bench-ent", &[&(i as u32).to_le_bytes()]);
        let tm = Instant::now();
        let ss_mdec = decaps_masked(&mut msk, &ct, &ent);
        mdec_total += tm.elapsed().as_secs_f64() * 1000.0;

        let tem = Instant::now();
        let ss_exp_mdec = decaps_masked_expanded(&mut emsk, &ct, &ent);
        exp_mdec_total += tem.elapsed().as_secs_f64() * 1000.0;

        let tm5 = Instant::now();
        let ss_mdec5 = decaps_masked(&mut msk5, &ct, &ent);
        mdec5_total += tm5.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(ss_enc, ss_mdec5, "5-share masked KEM roundtrip mismatch on iter {i}!");

        let ct_bytes = ct.to_bytes();
        let tb = Instant::now();
        let ss_bm = baremetal::decaps_baremetal(params, &bm_esk, &bm_vsk, &ct_bytes, &mut bm_fp, &mut bm_u8)
            .expect("bare-metal decaps");
        bm_dec_total += tb.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(ss_enc, ss_bm, "Bare-metal decaps mismatch on iter {i}!");

        assert_eq!(ct, ct_exp, "ExpandedKey CT mismatch on iter {i}!");
        assert_eq!(ss_enc, ss_exp_enc, "ExpandedKey Encaps SS mismatch on iter {i}!");
        assert_eq!(ss_enc, ss_dec, "KEM roundtrip mismatch on iter {i}!");
        assert_eq!(ss_enc, ss_exp_dec, "ExpandedKey Decaps SS mismatch on iter {i}!");
        assert_eq!(ss_enc, ss_mdec, "Masked KEM roundtrip mismatch on iter {i}!");
        assert_eq!(ss_enc, ss_exp_mdec, "Expanded Masked KEM roundtrip mismatch on iter {i}!");
    }

    // Verify PKE roundtrip & tamper rejection
    let msg = b"Post-quantum unstructured Oil-and-Vinegar PKE test message!";
    let aad = b"bivine-pke-aad";
    let m_pke = shake256_96(b"pke-m", &[&[params.id]]);
    let mut pke_ct = encrypt_deterministic(&pk, msg, aad, &m_pke);
    let dec = decrypt(&sk, &pke_ct, aad).expect("PKE decryption must succeed");
    assert_eq!(dec.as_slice(), msg);

    pke_ct.kem_ct.c.data_mut()[0] += Fp::ONE;
    assert!(decrypt(&sk, &pke_ct, aad).is_none(), "Tampered CT must fail!");

    println!(
        "{:<13} | o={:2} n={:3} K={:3} rE={:2} | PK={:6.1}KB CT={:4.1}KB | KG={:5.2}ms | Enc={:4.2}/{:4.2}ms | Dec={:4.2}/{:4.2}ms | Mask={:5.2}/{:5.2}ms | M5={:5.2}ms | BM={:5.2}ms | XOF={:4.2}ms",
        params.name,
        params.o,
        params.n,
        params.k,
        params.r_e,
        params.pk_bytes() as f64 / 1024.0,
        params.ct_bytes() as f64 / 1024.0,
        kg_ms,
        enc_total / iters as f64,
        exp_enc_total / iters as f64,
        dec_total / iters as f64,
        exp_dec_total / iters as f64,
        mdec_total / iters as f64,
        exp_mdec_total / iters as f64,
        mdec5_total / iters as f64,
        bm_dec_total / iters as f64,
        xof_1pass_ms,
    );
}

fn run_dudect(params: Params, samples: usize) {
    let seed = shake256_96(b"dudect-cli-key", &[&[params.id]]);
    let (pk, sk) = keygen_deterministic(params, &seed);
    let m = shake256_96(b"dudect-cli-m", &[&[params.id]]);
    let (ct_valid, ss_valid) = encaps_deterministic(&pk, &m);

    let mut ct_invalid = Ciphertext {
        c: ct_valid.c.clone(),
    };
    ct_invalid.c.data_mut()[0] += Fp::ONE;
    assert_eq!(decaps(&sk, &ct_valid), ss_valid);
    assert_ne!(decaps(&sk, &ct_invalid), ss_valid);

    // Warmup
    for _ in 0..20 {
        let _ = black_box(decaps(&sk, &ct_valid));
        let _ = black_box(decaps(&sk, &ct_invalid));
    }

    let mut t_valid = Vec::with_capacity(samples);
    let mut t_invalid = Vec::with_capacity(samples);
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..samples {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        if (rng & 1) == 0 {
            let t0 = Instant::now();
            let _ = black_box(decaps(&sk, &ct_valid));
            t_valid.push(t0.elapsed().as_nanos() as f64);

            let t1 = Instant::now();
            let _ = black_box(decaps(&sk, &ct_invalid));
            t_invalid.push(t1.elapsed().as_nanos() as f64);
        } else {
            let t1 = Instant::now();
            let _ = black_box(decaps(&sk, &ct_invalid));
            t_invalid.push(t1.elapsed().as_nanos() as f64);

            let t0 = Instant::now();
            let _ = black_box(decaps(&sk, &ct_valid));
            t_valid.push(t0.elapsed().as_nanos() as f64);
        }
    }

    // 5% symmetric trimming for OS scheduler jitter, following Reparaz et al. (dudect)
    t_valid.sort_by(|a, b| a.total_cmp(b));
    t_invalid.sort_by(|a, b| a.total_cmp(b));
    let trim = samples / 20;
    let tv = &t_valid[trim..samples - trim];
    let ti = &t_invalid[trim..samples - trim];

    let mean_v: f64 = tv.iter().sum::<f64>() / tv.len() as f64;
    let mean_i: f64 = ti.iter().sum::<f64>() / ti.len() as f64;
    let var_v: f64 = tv.iter().map(|x| (x - mean_v).powi(2)).sum::<f64>() / (tv.len() - 1) as f64;
    let var_i: f64 = ti.iter().map(|x| (x - mean_i).powi(2)).sum::<f64>() / (ti.len() - 1) as f64;
    let t_stat = (mean_v - mean_i) / (var_v / tv.len() as f64 + var_i / ti.len() as f64).sqrt();

    println!(
        "dudect {:<12} (N={:5}x2, trimmed={:4}x2) | valid={:8.1} us | invalid={:8.1} us | delta={:+6.2} us | |t|={:.3} (threshold 4.5)",
        params.name,
        samples,
        tv.len(),
        mean_v / 1000.0,
        mean_i / 1000.0,
        (mean_v - mean_i) / 1000.0,
        t_stat.abs(),
    );
}

fn run_dudect_masked(params: Params, samples: usize) {
    let seed = shake256_96(b"dudect-mask-key", &[&[params.id]]);
    let (pk, sk) = keygen_deterministic(params, &seed);
    let init_mask = shake256_32(b"dudect-mask-init", &[&[params.id]]);
    let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);
    let m = shake256_96(b"dudect-mask-m", &[&[params.id]]);
    let (ct_valid, ss_valid) = encaps_deterministic(&pk, &m);

    let mut ct_invalid = Ciphertext {
        c: ct_valid.c.clone(),
    };
    ct_invalid.c.data_mut()[0] += Fp::ONE;
    let ent0 = shake256_32(b"dudect-ent", &[b"check0"]);
    assert_eq!(decaps_masked_dfa(&mut msk, &ct_valid, &ent0).unwrap(), ss_valid);
    assert_ne!(decaps_masked_dfa(&mut msk, &ct_invalid, &ent0).unwrap(), ss_valid);

    let ent = shake256_32(b"dudect-ent", &[b"loop"]);
    for _ in 0..10 {
        let _ = black_box(decaps_masked_dfa(&mut msk, &ct_valid, &ent));
        let _ = black_box(decaps_masked_dfa(&mut msk, &ct_invalid, &ent));
    }

    let mut t_valid = Vec::with_capacity(samples);
    let mut t_invalid = Vec::with_capacity(samples);
    let mut rng: u64 = 0x517C_C1B7_2722_0A95;
    for _ in 0..samples {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        if (rng & 1) == 0 {
            let t0 = Instant::now();
            let _ = black_box(decaps_masked_dfa(&mut msk, &ct_valid, &ent));
            t_valid.push(t0.elapsed().as_nanos() as f64);

            let t1 = Instant::now();
            let _ = black_box(decaps_masked_dfa(&mut msk, &ct_invalid, &ent));
            t_invalid.push(t1.elapsed().as_nanos() as f64);
        } else {
            let t1 = Instant::now();
            let _ = black_box(decaps_masked_dfa(&mut msk, &ct_invalid, &ent));
            t_invalid.push(t1.elapsed().as_nanos() as f64);

            let t0 = Instant::now();
            let _ = black_box(decaps_masked_dfa(&mut msk, &ct_valid, &ent));
            t_valid.push(t0.elapsed().as_nanos() as f64);
        }
    }

    t_valid.sort_by(|a, b| a.total_cmp(b));
    t_invalid.sort_by(|a, b| a.total_cmp(b));
    let trim = samples / 20;
    let tv = &t_valid[trim..samples - trim];
    let ti = &t_invalid[trim..samples - trim];

    let mean_v: f64 = tv.iter().sum::<f64>() / tv.len() as f64;
    let mean_i: f64 = ti.iter().sum::<f64>() / ti.len() as f64;
    let var_v: f64 = tv.iter().map(|x| (x - mean_v).powi(2)).sum::<f64>() / (tv.len() - 1) as f64;
    let var_i: f64 = ti.iter().map(|x| (x - mean_i).powi(2)).sum::<f64>() / (ti.len() - 1) as f64;
    let t_stat = (mean_v - mean_i) / (var_v / tv.len() as f64 + var_i / ti.len() as f64).sqrt();

    println!(
        "dudect MASKED {:<12} (N={:4}x2, trimmed={:4}x2) | valid={:8.1} us | invalid={:8.1} us | delta={:+6.2} us | |t|={:.3} (threshold 4.5)",
        params.name,
        samples,
        tv.len(),
        mean_v / 1000.0,
        mean_i / 1000.0,
        (mean_v - mean_i) / 1000.0,
        t_stat.abs(),
    );
}

fn run_dudect_masked_expanded(params: Params, samples: usize) {
    let seed = shake256_96(b"dudect-expmask-key", &[&[params.id]]);
    let (pk, sk) = keygen_deterministic(params, &seed);
    let init_mask = shake256_32(b"dudect-expmask-init", &[&[params.id]]);
    let mut emsk = ExpandedMaskedSecretKey::from_masked_secret_key(
        MaskedSecretKey::from_secret_key(&sk, &init_mask),
    );
    let m = shake256_96(b"dudect-expmask-m", &[&[params.id]]);
    let (ct_valid, ss_valid) = encaps_deterministic(&pk, &m);

    let mut ct_invalid = Ciphertext {
        c: ct_valid.c.clone(),
    };
    ct_invalid.c.data_mut()[0] += Fp::ONE;
    let ent0 = shake256_32(b"dudect-expent", &[b"check0"]);
    assert_eq!(decaps_masked_expanded_dfa(&mut emsk, &ct_valid, &ent0).unwrap(), ss_valid);
    assert_ne!(decaps_masked_expanded_dfa(&mut emsk, &ct_invalid, &ent0).unwrap(), ss_valid);

    let ent = shake256_32(b"dudect-expent", &[b"loop"]);
    for _ in 0..10 {
        let _ = black_box(decaps_masked_expanded_dfa(&mut emsk, &ct_valid, &ent));
        let _ = black_box(decaps_masked_expanded_dfa(&mut emsk, &ct_invalid, &ent));
    }

    let mut t_valid = Vec::with_capacity(samples);
    let mut t_invalid = Vec::with_capacity(samples);
    let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
    for _ in 0..samples {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        if (rng & 1) == 0 {
            let t0 = Instant::now();
            let _ = black_box(decaps_masked_expanded_dfa(&mut emsk, &ct_valid, &ent));
            t_valid.push(t0.elapsed().as_nanos() as f64);

            let t1 = Instant::now();
            let _ = black_box(decaps_masked_expanded_dfa(&mut emsk, &ct_invalid, &ent));
            t_invalid.push(t1.elapsed().as_nanos() as f64);
        } else {
            let t1 = Instant::now();
            let _ = black_box(decaps_masked_expanded_dfa(&mut emsk, &ct_invalid, &ent));
            t_invalid.push(t1.elapsed().as_nanos() as f64);

            let t0 = Instant::now();
            let _ = black_box(decaps_masked_expanded_dfa(&mut emsk, &ct_valid, &ent));
            t_valid.push(t0.elapsed().as_nanos() as f64);
        }
    }

    t_valid.sort_by(|a, b| a.total_cmp(b));
    t_invalid.sort_by(|a, b| a.total_cmp(b));
    let trim = samples / 20;
    let tv = &t_valid[trim..samples - trim];
    let ti = &t_invalid[trim..samples - trim];

    let mean_v: f64 = tv.iter().sum::<f64>() / tv.len() as f64;
    let mean_i: f64 = ti.iter().sum::<f64>() / ti.len() as f64;
    let var_v: f64 = tv.iter().map(|x| (x - mean_v).powi(2)).sum::<f64>() / (tv.len() - 1) as f64;
    let var_i: f64 = ti.iter().map(|x| (x - mean_i).powi(2)).sum::<f64>() / (ti.len() - 1) as f64;
    let t_stat = (mean_v - mean_i) / (var_v / tv.len() as f64 + var_i / ti.len() as f64).sqrt();

    println!(
        "dudect EXP-MASKED {:<8} (N={:4}x2, trimmed={:4}x2) | valid={:8.1} us | invalid={:8.1} us | delta={:+6.2} us | |t|={:.3} (threshold 4.5)",
        params.name,
        samples,
        tv.len(),
        mean_v / 1000.0,
        mean_i / 1000.0,
        (mean_v - mean_i) / 1000.0,
        t_stat.abs(),
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--dudect") {
        println!("========================================================================================================================");
        println!("BiVine-KEM High-Sample dudect Welch's t-Test (Unmasked + Full 2-Share DPA/DFA Masked + Pre-Expanded Masked Decaps)");
        println!("========================================================================================================================");
        run_dudect(Params::TOY, 5000);
        run_dudect(Params::BIVINE_128, 400);
        run_dudect_masked(Params::TOY, 1000);
        run_dudect_masked(Params::BIVINE_128, 100);
        run_dudect_masked_expanded(Params::BIVINE_128, 100);
        return;
    }

    let arch = if cfg!(target_arch = "aarch64") {
        "ARM64 NEON + Fused 2-Pass Decaps"
    } else if cfg!(target_arch = "x86_64") {
        "x86_64 AVX2 + Fused 2-Pass Decaps"
    } else {
        "Portable Scalar + Fused 2-Pass Decaps"
    };
    println!("================================================================================================================================");
    println!("BiVine-KEM & BiVine-PKE Benchmark (Pure Rust, GF(2^8), Zero Structure, QROM FO^{{perp/}}, {arch})");
    println!("================================================================================================================================");
    bench_params(Params::TOY, 20);
    bench_params(Params::BIVINE_128, 10);
    bench_params(Params::BIVINE_192, 5);
    bench_params(Params::BIVINE_256, 3);
}
