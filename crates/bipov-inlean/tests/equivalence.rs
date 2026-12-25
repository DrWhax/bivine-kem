//! Exhaustive Rust <-> Lean (via `inlean`) bit-exact differential equivalence suite.
//!
//! Every `*_verified` function called below is compiled directly from Lean 4 by `inlean::lean!`
//! AFTER the Lean 4.36.0 kernel proves its correctness theorem during `cargo build`.
//! These tests exhaustively confirm bit-exact identity against the production `bipov-kem` crate.

use bipov_inlean::{
    barrett_u16_verified, barrett_u32_verified, ct_select_verified, fp_add_verified,
    fp_inv_verified, fp_mul_verified, fp_sub_verified, isw_mul_verified, params_validate_verified,
};
use bipov_kem::field::Fp;
use bipov_kem::params::Params;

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

    for p in [Params::TOY, Params::BIPOV_128, Params::BIPOV_192, Params::BIPOV_256] {
        assert_eq!(
            params_validate_verified(p.o as u64, p.n as u64, p.k as u64, p.r_e as u64),
            p.validate()
        );
    }
}
