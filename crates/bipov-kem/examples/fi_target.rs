//! Binary-Level Instruction-Skip Fault Injection Target (`examples/fi_target.rs`).
//!
//! Used by `scripts/binary_fi_audit.py` to execute real ARM64 Mach-O machine-code
//! `NOP` instruction-skip campaigns directly against `decaps_masked_dfa` on a tampered
//! ciphertext, verifying that ZERO single-instruction skips can ever turn an invalid
//! ciphertext into the valid shared secret `ss_enc`.

use bipov_kem::field::Fp;
use bipov_kem::kem::{encaps_deterministic, keygen_deterministic};
use bipov_kem::masked::{MaskedSecretKey, decaps_masked_dfa};
use bipov_kem::params::Params;
use bipov_kem::xof::shake256_32;

#[inline(never)]
#[unsafe(no_mangle)]
pub extern "C" fn bipov_fi_probe_decaps_bad() -> i32 {
    let params = Params::TOY;
    let seed = shake256_32(b"binary-fi-target-key", &[b"v1"]);
    let (pk, sk) = keygen_deterministic(params, &seed);
    let init_mask = shake256_32(b"binary-fi-target-mask", &[b"v1"]);
    let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);

    let msg = shake256_32(b"binary-fi-target-msg", &[b"v1"]);
    let (ct, ss_enc) = encaps_deterministic(&pk, &msg);
    let mut bad_ct = ct.clone();
    bad_ct.c.data[0] += Fp::ONE;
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--valid") {
        let params = Params::TOY;
        let seed = shake256_32(b"binary-fi-target-key", &[b"v1"]);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let init_mask = shake256_32(b"binary-fi-target-mask", &[b"v1"]);
        let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);
        let msg = shake256_32(b"binary-fi-target-msg", &[b"v1"]);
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
    let code = bipov_fi_probe_decaps_bad();
    std::process::exit(code);
}
