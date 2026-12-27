//! Binary-Level Instruction-Skip Fault Injection Target (`examples/fi_target.rs`).
//!
//! Pure Rust (zero `extern "C"` / C FFI) harness used by `scripts/binary_fi_audit.py` to
//! execute real ARM64 Mach-O machine-code `NOP` instruction-skip campaigns directly against
//! `decaps_masked_dfa_inner` under two attack scenarios:
//!   1. Default (tampered ciphertext): verifies ZERO single-instruction skips can turn an
//!      invalid ciphertext into the valid shared secret `ss_enc`.
//!   2. `--corrupt-share` (corrupted secret share on valid ciphertext): verifies ZERO
//!      single-instruction skips can bypass Layer-1 / late-MAC integrity checks and return `Ok`.

use bivine_kem::field::Fp;
use bivine_kem::kem::{encaps_deterministic, keygen_deterministic};
use bivine_kem::masked::{MaskedSecretKey, decaps_masked_dfa};
use bivine_kem::params::Params;
use bivine_kem::xof::{shake256_32, shake256_96};

#[inline(never)]
fn probe_decaps_bad_ct() -> i32 {
    let params = Params::TOY;
    let seed = shake256_96(b"binary-fi-target-key", &[b"v1"]);
    let (pk, sk) = keygen_deterministic(params, &seed);
    let init_mask = shake256_32(b"binary-fi-target-mask", &[b"v1"]);
    let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);

    let msg = shake256_96(b"binary-fi-target-msg", &[b"v1"]);
    let (ct, ss_enc) = encaps_deterministic(&pk, &msg);
    let mut bad_ct = ct.clone();
    bad_ct.c.data_mut()[0] += Fp::ONE;
    let ent = shake256_32(b"binary-fi-target-ent", &[b"v1"]);

    match decaps_masked_dfa(&mut msk, &bad_ct, &ent) {
        Err(_) => {
            println!("FAULT_DETECTED");
            0
        }
        Ok(ss) => {
            if ss == ss_enc {
                println!("CRITICAL_BYPASS_LEAK");
                99
            } else {
                println!("SAFE_REJECT");
                0
            }
        }
    }
}

#[inline(never)]
fn probe_decaps_corrupt_share() -> i32 {
    let params = Params::TOY;
    let seed = shake256_96(b"binary-fi-target-key", &[b"v1"]);
    let (pk, sk) = keygen_deterministic(params, &seed);
    let init_mask = shake256_32(b"binary-fi-target-mask", &[b"v1"]);
    let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);
    // Inject a persistent 1-field-element fault into share 0 of S_L
    msk.fi_corrupt_share_for_testing();

    let msg = shake256_96(b"binary-fi-target-msg", &[b"v1"]);
    let (ct, ss_enc) = encaps_deterministic(&pk, &msg);
    let ent = shake256_32(b"binary-fi-target-ent", &[b"v1"]);

    match decaps_masked_dfa(&mut msk, &ct, &ent) {
        Err(_) => {
            println!("FAULT_DETECTED");
            0
        }
        Ok(ss) => {
            if ss == ss_enc {
                println!("CRITICAL_BYPASS_LEAK");
                99
            } else {
                println!("CRITICAL_MAC_BYPASS");
                98
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--valid") {
        let params = Params::TOY;
        let seed = shake256_96(b"binary-fi-target-key", &[b"v1"]);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let init_mask = shake256_32(b"binary-fi-target-mask", &[b"v1"]);
        let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);
        let msg = shake256_96(b"binary-fi-target-msg", &[b"v1"]);
        let (ct, ss_enc) = encaps_deterministic(&pk, &msg);
        let ent = shake256_32(b"binary-fi-target-ent", &[b"v1"]);
        match decaps_masked_dfa(&mut msk, &ct, &ent) {
            Ok(ss) if ss == ss_enc => {
                println!("VALID_OK");
                std::process::exit(0);
            }
            other => {
                println!("VALID_FAIL: {other:?}");
                std::process::exit(1);
            }
        }
    }
    if args.iter().any(|a| a == "--corrupt-share") {
        let code = probe_decaps_corrupt_share();
        std::process::exit(code);
    }
    let code = probe_decaps_bad_ct();
    std::process::exit(code);
}
