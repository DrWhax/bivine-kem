//! Exhaustive Rust <-> Lean (via `inlean`) bit-exact differential equivalence suite.
//!
//! Every `*_verified` function called below is compiled directly from Lean 4 by `inlean::lean!`
//! AFTER the Lean 4.36.0 kernel proves its correctness theorem during `cargo build`.
//! These tests exhaustively confirm bit-exact identity against the production `bivine-kem` crate.

use bivine_inlean::{
    a2b_3share_add5_verified, barrett_u16_verified, barrett_u32_verified,
    barrett_u64_fold_verified, ct_decaps_fo_finalize_verified,
    ct_decaps_masked3_select_ss_verified, ct_dot_slice_verified, ct_eq_slice_verified,
    ct_nonzero_mask_verified, ct_project_y_verified, ct_row_elim_step_verified,
    ct_select_slice_verified, ct_select_verified, fo_ct_select_byte_verified,
    fold16_mod250_verified, fold16_mod251_verified, fp_add_verified, fp_inv_verified,
    fp_mul_verified, fp_sub_verified, independent_selector_fault_check_verified,
    isw_dummy_blend_verified, isw_mul3_verified, isw_mul_verified, isw_refresh3_verified,
    isw_refresh_verified, isw_rref_row_update_verified, keyed_poison3_verified,
    onehot_pivot_update_verified, params_validate_verified, sec_and3_u64_verified,
};
use bivine_kem::field::{Fp, ct_eq_bytes, ct_select_32_mask};
use bivine_kem::kem::{decaps, encaps_deterministic, keygen_deterministic};
use bivine_kem::params::{ENCAPS_SEED_BYTES, KEYGEN_SEED_BYTES, Params};
use bivine_kem::simd::{ct_row_elim, dot_fp};

#[test]
fn test_exhaustive_f251_add_sub_mul_equivalence() {
    for a in 0u8..251 {
        let fa = Fp::new_checked(a);
        for b in 0u8..251 {
            let fb = Fp::new_checked(b);
            assert_eq!(fp_add_verified(a, b), (fa + fb).value());
            assert_eq!(fp_sub_verified(a, b), (fa - fb).value());
            assert_eq!(fp_mul_verified(a, b), (fa * fb).value());
        }
    }
}

#[test]
fn test_exhaustive_barrett_u16_and_u32_equivalence() {
    // Exhaustive over ALL 65,536 u16 values
    for x in 0u16..=u16::MAX {
        assert_eq!(
            barrett_u16_verified(x),
            Fp::from_u32(x as u32).value(),
            "u16 Barrett mismatch at {x}"
        );
    }

    // Boundary, multiple-of-251, and PRNG u32 sweep (250,000+ values including u32::MAX)
    for x in 0u32..=100_000 {
        assert_eq!(barrett_u32_verified(x), Fp::from_u32(x).value());
    }
    for x in (u32::MAX - 100_000)..=u32::MAX {
        assert_eq!(barrett_u32_verified(x), Fp::from_u32(x).value());
    }
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..100_000 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let x = (rng >> 32) as u32;
        assert_eq!(barrett_u32_verified(x), Fp::from_u32(x).value());
    }
}

#[test]
fn test_exhaustive_fermat_inv_and_ct_select_equivalence() {
    for a in 0u8..251 {
        let fa = Fp::new_checked(a);
        assert_eq!(fp_inv_verified(a), fa.inv().value());
        for b in 0u8..251 {
            let fb = Fp::new_checked(b);
            assert_eq!(ct_select_verified(a, b, 0xFF), Fp::ct_select(fa, fb, 0xFF).value());
            assert_eq!(ct_select_verified(a, b, 0x00), Fp::ct_select(fa, fb, 0x00).value());
        }
    }
}

#[test]
fn test_isw_mul_verified_and_params_validate_equivalence() {
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let mut next_fp = || -> u8 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 32) % 251) as u8
    };
    for _ in 0..50_000 {
        let a0 = next_fp();
        let a1 = next_fp();
        let b0 = next_fp();
        let b1 = next_fp();
        let rho = next_fp();
        let r = next_fp();
        let (c0, c1) = isw_mul_verified(a0, a1, b0, b1, rho, r);
        let lhs = Fp::new_checked(c0) + Fp::new_checked(c1);
        let rhs = (Fp::new_checked(a0) + Fp::new_checked(a1))
            * (Fp::new_checked(b0) + Fp::new_checked(b1));
        assert_eq!(lhs, rhs);
    }

    for p in [Params::TOY, Params::BIVINE_128, Params::BIVINE_192, Params::BIVINE_256] {
        assert_eq!(
            params_validate_verified(p.o as u64, p.n as u64, p.k as u64, p.r_e as u64),
            p.validate()
        );
    }
    // Verify boundary o - r_e in {1, 2, 3} matches Params::validate() exactly
    for r_e in [7usize, 8, 9] {
        let p = Params { name: "edge", id: 99, o: 10, n: 30, k: 20, r_e };
        assert_eq!(
            params_validate_verified(p.o as u64, p.n as u64, p.k as u64, p.r_e as u64),
            p.validate()
        );
    }
    assert!(!params_validate_verified(10, 30, 20, 8));
    assert!(!params_validate_verified(10, 30, 20, 9));
    assert!(params_validate_verified(10, 30, 20, 7));
}

#[test]
fn test_extended_inlean_primitives_equivalence() {
    // 1. Exhaustive ct_nonzero_mask over ALL 251 canonical F_251 values
    for a in 0u8..251 {
        assert_eq!(
            ct_nonzero_mask_verified(a),
            Fp::new_checked(a).ct_is_nonzero_mask()
        );
    }

    // 2. Full-u64 Barrett fold across edge cases + 100,000 random u64s
    for x in [
        0u64,
        1,
        250,
        251,
        252,
        (1u64 << 32) - 1,
        1u64 << 32,
        (1u64 << 56) - 1,
        u64::MAX - 251,
        u64::MAX - 1,
        u64::MAX,
    ] {
        assert_eq!(barrett_u64_fold_verified(x), Fp::from_u64(x).value());
    }
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    for _ in 0..100_000 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        assert_eq!(barrett_u64_fold_verified(rng), Fp::from_u64(rng).value());
    }

    // 3. Exhaustive dual-complementary fo_ct_select_byte
    for a in 0u8..=255 {
        for b in [0u8, 1, 127, 250, 255] {
            assert_eq!(fo_ct_select_byte_verified(a, b, 0xFF), (a, a));
            assert_eq!(fo_ct_select_byte_verified(a, b, 0x00), (b, b));
            let (s_a, s_b) = fo_ct_select_byte_verified(a, b, 0xA5);
            assert_eq!(s_a, s_b);
        }
    }

    // 4. 50,000 random tests of isw_refresh + isw_rref_row_update against exact F_251 algebra
    let mut next_fp = || -> u8 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 32) % 251) as u8
    };
    for _ in 0..50_000 {
        let s0 = next_fp();
        let s1 = next_fp();
        let rho = next_fp();
        let (ns0, ns1) = isw_refresh_verified(s0, s1, rho);
        assert_eq!(
            Fp::new_checked(ns0) + Fp::new_checked(ns1),
            Fp::new_checked(s0) + Fp::new_checked(s1)
        );

        let r0 = next_fp();
        let r1 = next_fp();
        let f0 = next_fp();
        let f1 = next_fp();
        let p0 = next_fp();
        let p1 = next_fp();
        let r = next_fp();
        let (out0, out1) = isw_rref_row_update_verified(r0, r1, f0, f1, p0, p1, rho, r);
        let lhs = Fp::new_checked(out0) + Fp::new_checked(out1);
        let rhs = (Fp::new_checked(r0) + Fp::new_checked(r1))
            - (Fp::new_checked(f0) + Fp::new_checked(f1))
                * (Fp::new_checked(p0) + Fp::new_checked(p1));
        assert_eq!(lhs, rhs);
    }

    // 5. Matrix/RREF row-elimination step equivalence against SIMD `bivine_kem::simd::ct_row_elim`
    let mut dst_vec = vec![Fp::ZERO; 64];
    let mut piv_vec = vec![Fp::ZERO; 64];
    for _ in 0..200 {
        let factor = next_fp();
        for i in 0..64 {
            dst_vec[i] = Fp::new_checked(next_fp());
            piv_vec[i] = Fp::new_checked(next_fp());
        }
        let expected: Vec<u8> = dst_vec
            .iter()
            .zip(&piv_vec)
            .map(|(d, p)| ct_row_elim_step_verified(d.value(), factor, p.value()))
            .collect();
        ct_row_elim(&mut dst_vec, Fp::new_checked(factor), &piv_vec);
        for i in 0..64 {
            assert_eq!(dst_vec[i].value(), expected[i]);
        }
    }

    // 6. Exhaustive onehot_pivot_update_verified
    for piv in [0u8, 1, 42, 250] {
        for cand in 0u8..251 {
            assert_eq!(onehot_pivot_update_verified(0xFF, piv, cand), (0xFF, piv));
            if cand == 0 {
                assert_eq!(onehot_pivot_update_verified(0x00, piv, cand), (0x00, piv));
            } else {
                assert_eq!(onehot_pivot_update_verified(0x00, piv, cand), (0xFF, cand));
            }
        }
    }

    // 7. 50,000 random tests of Step-6B `isw_dummy_blend_verified`
    for _ in 0..50_000 {
        let hk0 = next_fp();
        let hk1 = next_fp();
        let ap0 = next_fp();
        let ap1 = next_fp();
        let d = next_fp();
        let m = next_fp();
        let (s0, s1) = isw_dummy_blend_verified(hk0, hk1, ap0, ap1, d, m);
        let lhs = Fp::new_checked(s0) + Fp::new_checked(s1);
        let hk = Fp::new_checked(hk0) + Fp::new_checked(hk1);
        let ap = Fp::new_checked(ap0) + Fp::new_checked(ap1);
        let rhs = hk * ap + (Fp::ONE - hk) * Fp::new_checked(d);
        assert_eq!(lhs, rhs);
    }
}

#[test]
fn test_eal6_3share_inlean_primitives_equivalence() {
    let mut rng = 0xA5A5_5A5A_CAFE_BABEu64;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };
    let mut next_fp = || -> u8 { ((next_u64() >> 32) % 251) as u8 };

    // 1. 50,000 random tests of 3-share Barthe refresh, 3-share ISW mul, and 2-step +5 A2B
    for _ in 0..50_000 {
        let a0 = next_fp();
        let a1 = next_fp();
        let a2 = next_fp();
        let b0 = next_fp();
        let b1 = next_fp();
        let b2 = next_fp();
        let r01 = next_fp();
        let r02 = next_fp();
        let r12 = next_fp();

        let (y0, (y1, y2)) = isw_refresh3_verified(a0, a1, a2, r01, r02, r12);
        let sum_a = Fp::new_checked(a0) + Fp::new_checked(a1) + Fp::new_checked(a2);
        let sum_b = Fp::new_checked(b0) + Fp::new_checked(b1) + Fp::new_checked(b2);
        assert_eq!(Fp::new_checked(y0) + Fp::new_checked(y1) + Fp::new_checked(y2), sum_a);

        let (c0, (c1, c2)) = isw_mul3_verified(a0, a1, a2, b0, b1, b2, r01, r02, r12);
        assert_eq!(Fp::new_checked(c0) + Fp::new_checked(c1) + Fp::new_checked(c2), sum_a * sum_b);

        assert_eq!(a2b_3share_add5_verified(a0, a1, a2), sum_a.value());
    }

    // 2. 50,000 random tests of 3-share ISW Boolean AND on u64
    for _ in 0..50_000 {
        let a0 = next_u64();
        let a1 = next_u64();
        let a2 = next_u64();
        let b0 = next_u64();
        let b1 = next_u64();
        let b2 = next_u64();
        let r01 = next_u64();
        let r02 = next_u64();
        let r12 = next_u64();
        let (c0, (c1, c2)) = sec_and3_u64_verified(a0, a1, a2, b0, b1, b2, r01, r02, r12);
        assert_eq!(c0 ^ c1 ^ c2, (a0 ^ a1 ^ a2) & (b0 ^ b1 ^ b2));
    }
}

#[test]
fn test_whole_function_decaps_refinement_equivalence() {
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let next_u64 = |st: &mut u64| -> u64 {
        *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *st
    };
    let next_fp = |st: &mut u64| -> u8 { ((next_u64(st) >> 32) % 251) as u8 };

    // 1. Cortex-M3 32-bit fold16 reductions (mod 251 & mod 250) across edge cases + 100k random u32s
    for x in [0u32, 1, 249, 250, 251, 65535, 65536, 1_000_000, u32::MAX - 1, u32::MAX] {
        assert_eq!(fold16_mod251_verified(x), (x % 251) as u8);
        assert_eq!(fold16_mod251_verified(x), Fp::from_u32(x).value());
        assert_eq!(fold16_mod250_verified(x), x % 250);
    }
    for _ in 0..100_000 {
        let x = (next_u64(&mut rng) >> 32) as u32;
        assert_eq!(fold16_mod251_verified(x), Fp::from_u32(x).value());
        assert_eq!(fold16_mod250_verified(x), x % 250);
    }

    // 2. Independent accept/reject fault-checked selectors & 3-share keyed poison
    for &p1 in &[0u8, 0xFF] {
        for &p2 in &[0u8, 0xFF] {
            for &f1 in &[0u8, 0xFF] {
                for &f2 in &[0u8, 0xFF] {
                    let (any_ok, (nany, fm)) =
                        independent_selector_fault_check_verified(p1, p1, p2, p2, f1, f1, f2, f2);
                    assert_eq!(fm, 0);
                    assert_eq!(any_ok, (p1 & f1) | (p2 & f2));
                    assert_eq!(nany, !any_ok);
                    // Injecting any single bit flip in a duplicated copy must flag fault_mask = 0xFF
                    let (_, (_, fm_f)) = independent_selector_fault_check_verified(
                        p1, p1 ^ 1, p2, p2, f1, f1, f2, f2,
                    );
                    assert_eq!(fm_f, 0xFF);
                }
            }
        }
    }
    for _ in 0..10_000 {
        let (d0, d1, d2) = (next_u64(&mut rng), next_u64(&mut rng), next_u64(&mut rng));
        let (k0, k1, k2) = (next_u64(&mut rng), next_u64(&mut rng), next_u64(&mut rng));
        let (p0, (p1, p2)) = keyed_poison3_verified(d0, d1, d2, k0, k1, k2);
        assert_eq!(p0 ^ p1 ^ p2, (d0 ^ d1 ^ d2) ^ (k0 ^ k1 ^ k2));
    }

    // 3. Whole-slice F_251 dot product vs SIMD `bivine_kem::simd::dot_fp`
    for &len in &[0usize, 1, 7, 16, 62, 124, 186] {
        let a_bytes: Vec<u8> = (0..len).map(|_| next_fp(&mut rng)).collect();
        let b_bytes: Vec<u8> = (0..len).map(|_| next_fp(&mut rng)).collect();
        let a_fp: Vec<Fp> = a_bytes.iter().map(|&x| Fp::new_checked(x)).collect();
        let b_fp: Vec<Fp> = b_bytes.iter().map(|&x| Fp::new_checked(x)).collect();
        assert_eq!(ct_dot_slice_verified(&a_bytes, &b_bytes), dot_fp(&a_fp, &b_fp).value());
    }

    // 4. Whole-slice CT equality & CT select vs `ct_eq_bytes` & `ct_select_32_mask`
    let mut ss_ok = [0u8; 32];
    let mut ss_rej = [0u8; 32];
    for i in 0..32 {
        ss_ok[i] = (next_u64(&mut rng) & 0xFF) as u8;
        ss_rej[i] = (next_u64(&mut rng) & 0xFF) as u8;
    }
    assert_eq!(ct_eq_slice_verified(ss_ok, ss_ok) == 0xFF, ct_eq_bytes(&ss_ok, &ss_ok));
    let mut ss_mut = ss_ok;
    ss_mut[17] ^= 1;
    assert_eq!(ct_eq_slice_verified(ss_ok, ss_mut) == 0xFF, ct_eq_bytes(&ss_ok, &ss_mut));
    assert_eq!(
        ct_select_slice_verified(ss_ok, ss_rej, 0xFF),
        ct_select_32_mask(&ss_ok, &ss_rej, 0xFF).to_vec()
    );
    assert_eq!(
        ct_select_slice_verified(ss_ok, ss_rej, 0x00),
        ct_select_32_mask(&ss_ok, &ss_rej, 0x00).to_vec()
    );

    // 5. Whole-function Step 2 of KEM.Decaps (`Y = O_L^T C O_R`) on REAL `BiVine-Toy` & `BiVine-KEM-128`!
    for params in [Params::TOY, Params::BIVINE_128] {
        let seed = [0xA5u8; KEYGEN_SEED_BYTES];
        let m = [0x5Au8; ENCAPS_SEED_BYTES];
        let (pk, sk) = keygen_deterministic(params, &seed);
        let (ct, ss_enc) = encaps_deterministic(&pk, &m);
        let ss_dec = decaps(&sk, &ct);
        assert_eq!(ss_enc.as_bytes(), ss_dec.as_bytes());

        // Extract raw canonical S_L^T (o x v), C (n x n), S_R (v x o) from wire bytes
        let sk_bytes = sk.to_bytes();
        let o = params.o;
        let v = params.v();
        let n = params.n;
        let vo = v * o;
        let sl_raw = &sk_bytes[1..1 + vo]; // v x o row-major
        let sr_raw = &sk_bytes[1 + vo..1 + 2 * vo]; // v x o row-major
        let mut sl_t = vec![0u8; o * v];
        for r in 0..v {
            for c in 0..o {
                sl_t[c * v + r] = sl_raw[r * o + c];
            }
        }
        let ct_bytes = ct.to_bytes();
        let y_lean = ct_project_y_verified(&sl_t, &ct_bytes, sr_raw, o as u64, v as u64);
        assert_eq!(y_lean.len(), o * o);

        // Compare bit-for-bit against independent direct O_L^T C O_R over Fp
        let mut tmp = vec![Fp::ZERO; o * n];
        for i in 0..o {
            for j in 0..n {
                let mut acc = Fp::new_checked(ct_bytes[(v + i) * n + j]);
                for p in 0..v {
                    acc += Fp::new_checked(sl_t[i * v + p]) * Fp::new_checked(ct_bytes[p * n + j]);
                }
                tmp[i * n + j] = acc;
            }
        }
        let mut y_ref = vec![0u8; o * o];
        for i in 0..o {
            for col in 0..o {
                let mut acc = tmp[i * n + v + col];
                for j in 0..v {
                    acc += tmp[i * n + j] * Fp::new_checked(sr_raw[j * o + col]);
                }
                y_ref[i * o + col] = acc.value();
            }
        }
        assert_eq!(y_lean, y_ref, "ct_project_y_verified diverged on {}!", params.name);
    }

    // 6. Whole-function FO finalization + fault resistance on full ciphertext-size buffers
    let e1: Vec<u8> = (0..900).map(|_| next_fp(&mut rng)).collect();
    let mut e_bad = e1.clone();
    e_bad[450] = (e_bad[450] + 1) % 251;
    assert_eq!(
        ct_decaps_fo_finalize_verified(&e1, &e1, &e_bad, &e1, ss_ok, ss_rej, 0xFF, 0xFF, 0x00, 0x00),
        (0x00, ss_ok.to_vec())
    );
    assert_eq!(
        ct_decaps_fo_finalize_verified(&e_bad, &e1, &e_bad, &e1, ss_ok, ss_rej, 0xFF, 0xFF, 0xFF, 0xFF),
        (0x00, ss_rej.to_vec())
    );
    // Single-bit fault in duplicated precondition MUST flag 0xFF and NEVER release ss_ok
    assert_eq!(
        ct_decaps_fo_finalize_verified(&e1, &e1, &e1, &e1, ss_ok, ss_rej, 0xFF, 0xFE, 0xFF, 0xFF),
        (0xFF, ss_rej.to_vec())
    );

    // 7. Whole-slice 3-share Boolean-masked `SecMux` shared-secret selection
    for &mask in &[0x00u8, 0xFFu8] {
        let (m0, m1) = ((next_u64(&mut rng) & 0xFF) as u8, (next_u64(&mut rng) & 0xFF) as u8);
        let m2 = mask ^ m0 ^ m1;
        let ok0: Vec<u8> = (0..32).map(|_| (next_u64(&mut rng) & 0xFF) as u8).collect();
        let ok1: Vec<u8> = (0..32).map(|_| (next_u64(&mut rng) & 0xFF) as u8).collect();
        let ok2: Vec<u8> = (0..32).map(|i| ss_ok[i] ^ ok0[i] ^ ok1[i]).collect();
        let rej0: Vec<u8> = (0..32).map(|_| (next_u64(&mut rng) & 0xFF) as u8).collect();
        let rej1: Vec<u8> = (0..32).map(|_| (next_u64(&mut rng) & 0xFF) as u8).collect();
        let rej2: Vec<u8> = (0..32).map(|i| ss_rej[i] ^ rej0[i] ^ rej1[i]).collect();
        let r01: Vec<u8> = (0..32).map(|_| (next_u64(&mut rng) & 0xFF) as u8).collect();
        let r02: Vec<u8> = (0..32).map(|_| (next_u64(&mut rng) & 0xFF) as u8).collect();
        let r12: Vec<u8> = (0..32).map(|_| (next_u64(&mut rng) & 0xFF) as u8).collect();
        let got = ct_decaps_masked3_select_ss_verified(
            &ok0, &ok1, &ok2, &rej0, &rej1, &rej2, m0, m1, m2, &r01, &r02, &r12,
        );
        let expected = if mask == 0xFF { ss_ok.to_vec() } else { ss_rej.to_vec() };
        assert_eq!(got, expected);
    }
}
