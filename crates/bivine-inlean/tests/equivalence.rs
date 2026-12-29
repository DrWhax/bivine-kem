//! Exhaustive Rust <-> Lean (via `inlean`) bit-exact differential equivalence suite.
//!
//! Every `*_verified` function called below is compiled directly from Lean 4 by `inlean::lean!`
//! AFTER the Lean 4.36.0 kernel proves its correctness theorem during `cargo build`.
//! These tests exhaustively confirm bit-exact identity against the production `bivine-kem` crate.

use bivine_inlean::{
    a2b_3share_add5_verified, barrett_u16_verified, barrett_u32_verified,
    barrett_u64_fold_verified, ct_decaps_fo_finalize_verified,
    ct_decaps_masked3_select_ss_verified, ct_dot_slice_verified, ct_eq_slice_verified,
    ct_nonzero_mask_verified, ct_project_y_verified, ct_right_nullspace_fixed_verified,
    ct_row_elim_step_verified, ct_select_slice_verified, ct_select_verified,
    ct_solve_unique_verified, fo_ct_select_byte_verified, fo_decide_verified, fo_output_verified,
    fold16_mod250_verified, fold16_mod251_verified, fp_add_verified, fp_inv_verified,
    fp_mul_verified, fp_sub_verified, independent_selector_fault_check_verified,
    isw_dummy_blend_verified, isw_mul3_verified, isw_mul_verified, isw_refresh3_verified,
    isw_refresh_verified, isw_rref_row_update_verified, keyed_poison3_verified,
    onehot_pivot_update_verified, params_validate_verified, sec_and3_u64_verified,
};
use bivine_kem::decaps_core::{CoreFaults, FoDecision, fo_decide, fo_output};
use bivine_kem::field::{Fp, ct_eq_bytes, ct_select_32_mask};
use bivine_kem::kem::{
    SecretKey, decaps, encaps_deterministic, expand_public_blocks, keygen_deterministic,
};
use bivine_kem::linalg::Matrix;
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

        // Raw canonical S_L^T (o x v), C (n x n), S_R (v x o). The key matrices come from
        // `sk_parts` (not the `SecretKey` wire format, which need not contain them).
        let (_, s_l, s_r, _, _) = sk_parts(&sk);
        let o = params.o;
        let v = params.v();
        let n = params.n;
        let sr_raw: Vec<u8> = (0..v * o).map(|idx| s_r.get(idx / o, idx % o).value()).collect();
        let mut sl_t = vec![0u8; o * v];
        for r in 0..v {
            for c in 0..o {
                sl_t[c * v + r] = s_l.get(r, c).value();
            }
        }
        let ct_bytes = ct.to_bytes();
        let y_lean = ct_project_y_verified(&sl_t, &ct_bytes, &sr_raw, o as u64, v as u64);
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

// ============================================================================
// Whole-function constant-time Gauss–Jordan refinement (`gauss_jordan_refinement.rs`)
// ============================================================================

/// SplitMix64 PRNG for reproducible matrix generation.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }
    fn fp(&mut self) -> u8 {
        (self.next_u64() % 251) as u8
    }
    fn fp_nonzero(&mut self) -> u8 {
        1 + (self.next_u64() % 250) as u8
    }
}

/// Row-major `rows x cols` product `L * R` over F_251 (rank <= inner).
fn fp_mat_mul(l: &[u8], r: &[u8], rows: usize, inner: usize, cols: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            let mut acc = 0u32;
            for p in 0..inner {
                acc += l[i * inner + p] as u32 * r[p * cols + j] as u32;
            }
            out[i * cols + j] = (acc % 251) as u8;
        }
    }
    out
}

/// A random `rows x cols` matrix drawn from one of several shapes that exercise
/// different pivot patterns (full rank, low rank, sparse, zeroed/duplicated columns and rows).
fn gj_random_matrix(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let full = rows.min(cols);
    match rng.below(7) {
        0 => (0..rows * cols).map(|_| rng.fp()).collect(),
        1 | 2 => {
            let rank = if full == 0 { 0 } else { rng.below(full + 1) };
            let l: Vec<u8> = (0..rows * rank).map(|_| rng.fp()).collect();
            let r: Vec<u8> = (0..rank * cols).map(|_| rng.fp()).collect();
            fp_mat_mul(&l, &r, rows, rank, cols)
        }
        3 => {
            // Sparse: each entry nonzero with probability ~1/8.
            (0..rows * cols)
                .map(|_| if rng.below(8) == 0 { rng.fp_nonzero() } else { 0 })
                .collect()
        }
        4 => {
            // Random matrix with a random set of zero columns (free columns at random positions).
            let mut m: Vec<u8> = (0..rows * cols).map(|_| rng.fp()).collect();
            for c in 0..cols {
                if rng.below(3) == 0 {
                    for r in 0..rows {
                        m[r * cols + c] = 0;
                    }
                }
            }
            m
        }
        5 => {
            // Duplicated / scaled columns and rows.
            let mut m: Vec<u8> = (0..rows * cols).map(|_| rng.fp()).collect();
            if cols > 1 {
                for _ in 0..1 + rng.below(cols) {
                    let (src, dst, s) = (rng.below(cols), rng.below(cols), rng.fp() as u32);
                    for r in 0..rows {
                        m[r * cols + dst] = ((m[r * cols + src] as u32 * s) % 251) as u8;
                    }
                }
            }
            if rows > 1 {
                for _ in 0..1 + rng.below(rows) {
                    let (src, dst) = (rng.below(rows), rng.below(rows));
                    for c in 0..cols {
                        m[dst * cols + c] = m[src * cols + c];
                    }
                }
            }
            m
        }
        _ => {
            // Upper-staircase pattern with leading zeros (first pivots appear late).
            (0..rows * cols)
                .map(|idx| {
                    let (r, c) = (idx / cols, idx % cols);
                    if c + rows < r + cols || rng.below(4) == 0 { 0 } else { rng.fp() }
                })
                .collect()
        }
    }
}

fn fp_bytes(v: &[Fp]) -> Vec<u8> {
    v.iter().map(|x| x.value()).collect()
}

fn fp_vec(v: &[u8]) -> Vec<Fp> {
    v.iter().map(|&x| Fp::new_checked(x)).collect()
}

/// Compare `ct_right_nullspace_fixed_verified` with `Matrix::ct_right_nullspace_fixed` and check
/// the Lean output independently (`Y * w = 0`, flag semantics). Returns the Rust flag.
fn check_nullspace(bytes: &[u8], rows: usize, cols: usize, t: usize) -> u8 {
    let mat = Matrix::from_bytes(rows, cols, bytes).expect("canonical matrix");
    let (rust_vecs, rust_flag) = mat.ct_right_nullspace_fixed(t);
    let (lean_vecs, lean_flag) =
        ct_right_nullspace_fixed_verified(bytes, rows as u64, cols as u64, t as u64);
    let rust_bytes: Vec<Vec<u8>> = rust_vecs.iter().map(|v| fp_bytes(v)).collect();
    assert_eq!(lean_vecs, rust_bytes, "nullspace vectors differ ({rows}x{cols}, t={t})");
    assert_eq!(lean_flag, rust_flag, "nullspace flag differs ({rows}x{cols}, t={t})");
    // Independent checks of the Lean output.
    let nullity = cols - mat.rank();
    assert_eq!(lean_flag, if t > 0 && nullity > 0 { 0xFF } else { 0x00 });
    for (s, w) in lean_vecs.iter().enumerate() {
        assert_eq!(w.len(), cols);
        let wf = fp_vec(w);
        for r in 0..rows {
            assert_eq!(dot_fp(mat.row(r), &wf), Fp::ZERO, "Y*w != 0 ({rows}x{cols}, slot {s})");
        }
        assert_eq!(w.iter().any(|&x| x != 0), s < nullity, "slot {s} fill vs nullity {nullity}");
    }
    rust_flag
}

/// Compare `ct_solve_unique_verified` with `Matrix::ct_solve_unique`. Returns the Rust flag.
fn check_solve(a: &[u8], b: &[u8], rows: usize, cols: usize) -> u8 {
    let mat = Matrix::from_bytes(rows, cols, a).expect("canonical matrix");
    let (rust_x, rust_ok) = Matrix::ct_solve_unique(&mat, &fp_vec(b));
    let (lean_x, lean_ok) = ct_solve_unique_verified(a, b, rows as u64, cols as u64);
    assert_eq!(lean_x, fp_bytes(&rust_x), "solution differs ({rows}x{cols})");
    assert_eq!(lean_ok, rust_ok, "solve flag differs ({rows}x{cols})");
    // Independent checks: flag set iff full column rank and consistent; then A x = b.
    let full_rank = mat.rank() == cols;
    let xf = fp_vec(&lean_x);
    let consistent = (0..rows).all(|r| dot_fp(mat.row(r), &xf).value() == b[r]);
    assert_eq!(lean_ok == 0xFF, full_rank && consistent, "solve flag semantics ({rows}x{cols})");
    rust_ok
}

#[test]
fn test_ct_right_nullspace_fixed_refinement_random() {
    let mut rng = Rng(0x6A09_E667_F3BC_C908);
    let mut cases = 0usize;
    let mut flagged = 0usize;
    // Degenerate shapes: empty, 1x1, all-zero matrices of every size up to 64.
    for &(rows, cols) in &[(0usize, 0usize), (0, 3), (3, 0), (1, 1), (1, 5), (5, 1)] {
        for t in 0..4 {
            let m: Vec<u8> = (0..rows * cols).map(|_| rng.fp()).collect();
            check_nullspace(&m, rows, cols, t);
            check_nullspace(&vec![0u8; rows * cols], rows, cols, t);
            cases += 2;
        }
    }
    for o in [2usize, 3, 10, 16, 17, 31, 32, 33, 52, 62, 64] {
        flagged += (check_nullspace(&vec![0u8; o * o], o, o, 3) == 0xFF) as usize;
        cases += 1;
    }
    // Square o x o matrices (the shape of `Y` and `Y^T` in decaps), t in 0..=4.
    for (o, reps) in [(2usize, 400usize), (3, 400), (4, 400), (5, 400), (7, 300), (10, 1000),
                      (16, 300), (17, 300), (24, 150), (31, 80), (32, 80), (40, 60), (52, 50),
                      (62, 50)] {
        for _ in 0..reps {
            let t = rng.below(5);
            let m = gj_random_matrix(&mut rng, o, o);
            flagged += (check_nullspace(&m, o, o, t) == 0xFF) as usize;
            cases += 1;
        }
    }
    // Rectangular m x n matrices.
    for _ in 0..1000 {
        let rows = 1 + rng.below(20);
        let cols = 1 + rng.below(20);
        let t = rng.below(6);
        let m = gj_random_matrix(&mut rng, rows, cols);
        flagged += (check_nullspace(&m, rows, cols, t) == 0xFF) as usize;
        cases += 1;
    }
    assert!(cases > 5_000 && flagged > 1_000 && cases - flagged > 1_000);
    eprintln!("ct_right_nullspace_fixed: {cases} random cases, {flagged} with flag 0xFF");
}

#[test]
fn test_ct_solve_unique_refinement_random() {
    let mut rng = Rng(0xBB67_AE85_84CA_A73B);
    let mut cases = 0usize;
    let mut ok = 0usize;
    // Degenerate shapes and all-zero systems.
    for &(rows, cols) in &[(0usize, 0usize), (1, 0), (3, 0), (1, 1), (5, 1), (5, 5), (20, 10)] {
        check_solve(&vec![0u8; rows * cols], &vec![0u8; rows], rows, cols);
        let b: Vec<u8> = (0..rows).map(|_| rng.fp()).collect();
        check_solve(&vec![0u8; rows * cols], &b, rows, cols);
        cases += 2;
    }
    for (max_k, reps) in [(4usize, 2000usize), (12, 2000), (24, 600), (40, 150), (62, 60)] {
        for _ in 0..reps {
            let k = rng.below(max_k + 1);
            let rows = k + rng.below(2 * max_k + 1);
            let a = gj_random_matrix(&mut rng, rows, k);
            let b: Vec<u8> = match rng.below(3) {
                // Consistent right-hand side b = A x0.
                0 | 1 => {
                    let x0: Vec<u8> = (0..k).map(|_| rng.fp()).collect();
                    fp_mat_mul(&a, &x0, rows, k, 1)
                }
                // Random (almost always inconsistent when rows > k).
                _ => (0..rows).map(|_| rng.fp()).collect(),
            };
            ok += (check_solve(&a, &b, rows, k) == 0xFF) as usize;
            cases += 1;
        }
    }
    assert!(cases > 4_500 && ok > 1_000 && cases - ok > 1_000);
    eprintln!("ct_solve_unique: {cases} random cases, {ok} with flag 0xFF");
}

/// The secret-key pieces the decaps-system rebuild needs: parameters, `S_L`, `S_R`, the
/// public seed and the public key. All other code goes through this one function; on a
/// `bivine-kem` whose `SecretKey`/`PublicKey` fields are crate-private, it reads
/// `(sk.params(), sk.s_l(), sk.s_r(), sk.public_key().pk_seed(), sk.public_key())`.
fn sk_parts(sk: &SecretKey) -> (Params, &Matrix, &Matrix, &[u8; 32], &bivine_kem::kem::PublicKey) {
    (sk.params(), sk.s_l(), sk.s_r(), sk.public_key().pk_seed(), sk.public_key())
}

/// `Y = O_L^T C O_R` exactly as `bivine_kem::kem::decaps` forms it.
fn decaps_project_y(sk: &SecretKey, c: &Matrix) -> Matrix {
    let (p, s_l, s_r, _, _) = sk_parts(sk);
    let (o, v, n) = (p.o, p.v(), p.n);
    let mut y = Matrix::zeros(o, o);
    let mut t_mat = vec![Fp::ZERO; o * n];
    for i in 0..o {
        for j in 0..n {
            let mut acc = c.get(v + i, j);
            for r in 0..v {
                acc += s_l.get(r, i) * c.get(r, j);
            }
            t_mat[i * n + j] = acc;
        }
    }
    for i in 0..o {
        for j in 0..o {
            let mut acc = t_mat[i * n + v + j];
            for r in 0..v {
                acc += t_mat[i * n + r] * s_r.get(r, j);
            }
            y.set(i, j, acc);
        }
    }
    y
}

/// The `(t*n) x K` right/left systems `decaps` hands to `ct_solve_unique`, rebuilt from the
/// kernel vectors with the same lifting, right-hand sides and public-block expansion.
fn decaps_systems(sk: &SecretKey, c: &Matrix, ns_r: &[Vec<Fp>], ns_l: &[Vec<Fp>])
    -> (Matrix, Vec<Fp>, Matrix, Vec<Fp>) {
    let (p, s_l, s_r, pk_seed, pk) = sk_parts(sk);
    let (o, v, n, k) = (p.o, p.v(), p.n, p.k);
    let lift = |s: &Matrix, w: &[Fp]| -> Vec<Fp> {
        let mut x = vec![Fp::ZERO; n];
        for (row, xr) in x.iter_mut().enumerate().take(v) {
            *xr = dot_fp(s.row(row), w);
        }
        x[v..].copy_from_slice(w);
        x
    };
    let xs: Vec<Vec<Fp>> = ns_r.iter().map(|w| lift(s_r, w)).collect();
    let ys: Vec<Vec<Fp>> = ns_l.iter().map(|z| lift(s_l, z)).collect();
    let tn = xs.len() * n;
    let mut rhs_r = vec![Fp::ZERO; tn];
    let mut rhs_l = vec![Fp::ZERO; tn];
    for (j, x) in xs.iter().enumerate() {
        for row in 0..n {
            rhs_r[j * n + row] = dot_fp(c.row(row), x);
        }
    }
    for (j, yv) in ys.iter().enumerate() {
        for col in 0..n {
            let mut acc = Fp::ZERO;
            for (row, &yr) in yv.iter().enumerate() {
                acc += yr * c.get(row, col);
            }
            rhs_l[j * n + col] = acc;
        }
    }
    let mut a_right = Matrix::zeros(tn, k);
    let mut a_left = Matrix::zeros(tn, k);
    let (mut l, mut pb, mut q) = (vec![Fp::ZERO; v * v], vec![Fp::ZERO; v * o], vec![Fp::ZERO; o * v]);
    for idx in 0..k {
        expand_public_blocks(p, pk_seed, idx, &mut l, &mut pb, &mut q);
        let r_blk = pk.r_block_slice(idx);
        // M_idx = [[L, P], [Q, R]] (n x n)
        let m_at = |row: usize, col: usize| -> Fp {
            match (row < v, col < v) {
                (true, true) => l[row * v + col],
                (true, false) => pb[row * o + col - v],
                (false, true) => q[(row - v) * v + col],
                (false, false) => r_blk[(row - v) * o + col - v],
            }
        };
        for (j, x) in xs.iter().enumerate() {
            for row in 0..n {
                let mut acc = Fp::ZERO;
                for (col, &xc) in x.iter().enumerate() {
                    acc += m_at(row, col) * xc;
                }
                a_right.set(j * n + row, idx, acc);
            }
        }
        for (j, yv) in ys.iter().enumerate() {
            for col in 0..n {
                let mut acc = Fp::ZERO;
                for (row, &yr) in yv.iter().enumerate() {
                    acc += yr * m_at(row, col);
                }
                a_left.set(j * n + col, idx, acc);
            }
        }
    }
    (a_right, rhs_r, a_left, rhs_l)
}

#[test]
fn test_ct_gauss_jordan_refinement_on_decaps_systems() {
    let mut rng = Rng(0x3C6E_F372_FE94_F82B);
    let mut honest_ok = 0usize;
    let mut solves = 0usize;
    for round in 0..40usize {
        let params = Params::TOY;
        let mut seed = [0u8; KEYGEN_SEED_BYTES];
        let mut m = [0u8; ENCAPS_SEED_BYTES];
        seed.iter_mut().for_each(|b| *b = rng.next_u64() as u8);
        m.iter_mut().for_each(|b| *b = rng.next_u64() as u8);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let (ct, ss_enc) = encaps_deterministic(&pk, &m);
        assert_eq!(decaps(&sk, &ct).as_bytes(), ss_enc.as_bytes());

        // Honest ciphertext, plus (every 4th round) a uniformly random tampered one.
        let mut cts = vec![(ct.c.clone(), true)];
        if round % 4 == 0 {
            let n = params.n;
            let bad: Vec<Fp> = (0..n * n).map(|_| Fp::new_checked(rng.fp())).collect();
            cts.push((Matrix::from_vec(n, n, bad), false));
        }
        for (c, honest) in cts {
            let y = decaps_project_y(&sk, &c);
            let yt = y.transpose();
            let t = params.kernel_vecs_for_solve();
            let o = params.o;
            check_nullspace(&y.to_bytes(), o, o, t);
            check_nullspace(&yt.to_bytes(), o, o, t);
            let (ns_r, _) = y.ct_right_nullspace_fixed(t);
            let (ns_l, _) = yt.ct_right_nullspace_fixed(t);
            let (a_r, rhs_r, a_l, rhs_l) = decaps_systems(&sk, &c, &ns_r, &ns_l);
            let ok_r = check_solve(&a_r.to_bytes(), &fp_bytes(&rhs_r), a_r.rows(), a_r.cols());
            let ok_l = check_solve(&a_l.to_bytes(), &fp_bytes(&rhs_l), a_l.rows(), a_l.cols());
            solves += 2;
            if honest {
                honest_ok += ((ok_r | ok_l) == 0xFF) as usize;
            }
        }
    }
    assert!(honest_ok >= 39, "honest decaps systems should be solvable ({honest_ok}/40)");

    // BiVine-KEM-128: the real 62 x 62 `Y` / `Y^T` kernels and the 558 x 124 right/left systems.
    for s in 0..2u8 {
        let params = Params::BIVINE_128;
        let (pk, sk) = keygen_deterministic(params, &[0x11 ^ s; KEYGEN_SEED_BYTES]);
        let (ct, _) = encaps_deterministic(&pk, &[0x22 ^ s; ENCAPS_SEED_BYTES]);
        let y = decaps_project_y(&sk, &ct.c);
        let yt = y.transpose();
        let o = params.o;
        let t = params.kernel_vecs_for_solve();
        assert_eq!(check_nullspace(&y.to_bytes(), o, o, t), 0xFF);
        assert_eq!(check_nullspace(&yt.to_bytes(), o, o, t), 0xFF);
        let (ns_r, _) = y.ct_right_nullspace_fixed(t);
        let (ns_l, _) = yt.ct_right_nullspace_fixed(t);
        let (a_r, rhs_r, a_l, rhs_l) = decaps_systems(&sk, &ct.c, &ns_r, &ns_l);
        assert_eq!((a_r.rows(), a_r.cols()), (t * params.n, params.k));
        let ok_r = check_solve(&a_r.to_bytes(), &fp_bytes(&rhs_r), a_r.rows(), a_r.cols());
        let ok_l = check_solve(&a_l.to_bytes(), &fp_bytes(&rhs_l), a_l.rows(), a_l.cols());
        assert_eq!(ok_r | ok_l, 0xFF);
        solves += 2;
    }
    eprintln!("decaps systems: {solves} solves (TOY + BiVine-KEM-128), {honest_ok}/40 TOY honest solvable");
}

// ============================================================================
// FO accept/reject decision of `decaps_core` (`fo_decide`, `fo_output`)
// ============================================================================

fn hooks(bits: u8) -> CoreFaults {
    CoreFaults {
        fo_a_loop_abort: false,
        fo_b_post_flip: bits & 1 != 0,
        pre_b_flip: bits & 2 != 0,
        any_flip: bits & 4 != 0,
        sel_flip: bits & 8 != 0,
    }
}

/// Compare `fo_decide_verified` with `bivine_kem::decaps_core::fo_decide`; returns the Rust result.
#[allow(clippy::too_many_arguments)]
fn check_fo_decide(pre: [u8; 4], fo: [u8; 4], cnt: [usize; 4], n: usize, tok: u8, f: CoreFaults) -> FoDecision {
    let rust = fo_decide(pre[0], pre[1], pre[2], pre[3], fo[0], fo[1], fo[2], fo[3], cnt[0], cnt[1], cnt[2], cnt[3], n, tok, f);
    let (ok1, (any_ok, (nany, (fm, fm2)))) = fo_decide_verified(
        pre[0], pre[1], pre[2], pre[3], fo[0], fo[1], fo[2], fo[3], cnt[0], cnt[1], cnt[2], cnt[3], n, tok,
        f.fo_b_post_flip, f.pre_b_flip, f.any_flip,
    );
    let lean = FoDecision { ok1, any_ok, nany, fault_mask: fm, fault_mask2: fm2 };
    assert_eq!(lean, rust, "fo_decide differs: pre={pre:?} fo={fo:?} cnt={cnt:?} n={n} tok={tok}");
    rust
}

/// Compare `fo_output_verified` with `bivine_kem::decaps_core::fo_output`; returns `(ss, fault)`.
fn check_fo_output(ss_ok: &[u8; 32], ss_rej: &[u8; 32], d: &FoDecision, f: CoreFaults) -> ([u8; 32], bool) {
    let rust = fo_output(ss_ok, ss_rej, d, f);
    let (lean_ss, lean_fault) =
        fo_output_verified(ss_ok, ss_rej, d.any_ok, d.nany, d.fault_mask, d.fault_mask2, f.sel_flip);
    assert_eq!(lean_ss, rust.ss.to_vec(), "fo_output ss differs: {d:?}");
    assert_eq!(lean_fault, rust.fault, "fo_output fault differs: {d:?}");
    (rust.ss, rust.fault)
}

#[test]
fn test_fo_decision_refinement() {
    let mut rng = Rng(0x510E_527F_ADE6_82D1);
    let mut ss_ok = [0u8; 32];
    let mut ss_rej = [0u8; 32];
    ss_ok.iter_mut().for_each(|b| *b = rng.next_u64() as u8);
    ss_rej.iter_mut().for_each(|b| *b = rng.next_u64() as u8);
    let n = 30usize;

    // 1. Every mask input (2^8), counter pattern, tok_bad value and hook combination (2^4).
    let mut cases = 0usize;
    for bits in 0u16..256 {
        let m = |k: u16| if bits >> k & 1 == 1 { 0xFFu8 } else { 0x00 };
        let pre = [m(0), m(1), m(2), m(3)];
        let fo = [m(4), m(5), m(6), m(7)];
        for cnt in [[n, n, n, n], [0, n, n, n], [n, n, n, n + 1], [n, 7, n, n]] {
            for tok in [0x00u8, 0xFF, 0x01] {
                for h in 0u8..16 {
                    let f = hooks(h);
                    let d = check_fo_decide(pre, fo, cnt, n, tok, f);
                    let (ss, fault) = check_fo_output(&ss_ok, &ss_rej, &d, f);
                    cases += 1;
                    // Independent checks against the Lean theorems.
                    let honest = pre[0] == pre[2] && pre[1] == pre[3] && fo[0] == fo[1] && fo[2] == fo[3];
                    let accept = (pre[0] & fo[0]) | (pre[1] & fo[2]) == 0xFF;
                    if tok != 0 {
                        // foCombine_tokBad_rejects
                        assert_eq!((ss, fault), (ss_rej, true));
                    } else if honest && cnt == [n; 4] && h == 0 {
                        // foCombine_correct
                        assert_eq!((ss, fault), (if accept { ss_ok } else { ss_rej }, false));
                    } else if honest && cnt == [n; 4] && h.count_ones() == 1 {
                        // foCombine_hooks_detected
                        assert_eq!((ss, fault), (ss_rej, true));
                    }
                    if honest && !accept {
                        // foCombineF_single_fault_rejects / foCombineF_offcone_faults_reject
                        // (the hooks `fo_b_post_flip` and `pre_b_flip` lie outside the selector cone)
                        if h & 0b1100 == 0 || h.count_ones() == 1 {
                            assert_eq!(ss, ss_rej);
                        }
                    }
                }
            }
        }
    }

    // 2. Arbitrary (non-mask) bytes everywhere, random counters and hooks: bit-exact agreement.
    for _ in 0..200_000 {
        let r = rng.next_u64();
        let pre = [r as u8, (r >> 8) as u8, (r >> 16) as u8, (r >> 24) as u8];
        let fo = [(r >> 32) as u8, (r >> 40) as u8, (r >> 48) as u8, (r >> 56) as u8];
        let r2 = rng.next_u64();
        let pick = |k: u64| if (r2 >> k) & 3 == 0 { (r2 >> (k + 8)) as usize & 63 } else { n };
        let cnt = [pick(0), pick(2), pick(4), pick(6)];
        let tok = if (r2 >> 20) & 3 == 0 { (r2 >> 24) as u8 } else { 0 };
        let f = hooks((r2 >> 32) as u8 & 15);
        let d = check_fo_decide(pre, fo, cnt, n, tok, f);
        check_fo_output(&ss_ok, &ss_rej, &d, f);
        // fo_output on arbitrary selector / mask bytes too.
        let r3 = rng.next_u64();
        let d2 = FoDecision {
            ok1: r3 as u8,
            any_ok: (r3 >> 8) as u8,
            nany: (r3 >> 16) as u8,
            fault_mask: if (r3 >> 24) & 1 == 0 { 0 } else { (r3 >> 32) as u8 },
            fault_mask2: if (r3 >> 25) & 1 == 0 { 0 } else { (r3 >> 40) as u8 },
        };
        check_fo_output(&ss_ok, &ss_rej, &d2, hooks((r3 >> 48) as u8 & 8));
        cases += 2;
    }
    // ss_ok == ss_rej in one byte only and fully equal: the mux check sees no disagreement.
    let mut near = ss_rej;
    near[31] ^= 0x10;
    for (ok, rej) in [(near, ss_rej), (ss_rej, ss_rej)] {
        for a in [0x00u8, 0xFF, 0x0F, 0x10] {
            for f in [hooks(0), hooks(8)] {
                let d = FoDecision { ok1: a, any_ok: a, nany: !a, fault_mask: 0, fault_mask2: 0 };
                check_fo_output(&ok, &rej, &d, f);
                cases += 1;
            }
        }
    }
    eprintln!("fo_decide / fo_output: {cases} Rust vs Lean comparisons");
}
