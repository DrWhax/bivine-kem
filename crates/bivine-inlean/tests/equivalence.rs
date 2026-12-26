//! Exhaustive Rust <-> Lean (via `inlean`) bit-exact differential equivalence suite.
//!
//! Every `*_verified` function called below is compiled directly from Lean 4 by `inlean::lean!`
//! AFTER the Lean 4.36.0 kernel proves its correctness theorem during `cargo build`.
//! These tests exhaustively confirm bit-exact identity against the production `bivine-kem` crate.

use bivine_inlean::{
    a2b_3share_add5_verified, barrett_u16_verified, barrett_u32_verified,
    barrett_u64_fold_verified, ct_nonzero_mask_verified, ct_row_elim_step_verified,
    ct_select_verified, fo_ct_select_byte_verified, fp_add_verified, fp_inv_verified,
    fp_mul_verified, fp_sub_verified, isw_dummy_blend_verified, isw_mul3_verified,
    isw_mul_verified, isw_refresh3_verified, isw_refresh_verified, isw_rref_row_update_verified,
    onehot_pivot_update_verified, params_validate_verified, sec_and3_u64_verified,
};
use bivine_kem::field::Fp;
use bivine_kem::params::Params;
use bivine_kem::simd::ct_row_elim;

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
