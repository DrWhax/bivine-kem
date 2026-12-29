//! Binary-level instruction-skip fault-injection target (`examples/fi_target.rs`).
//!
//! Pure Rust harness for `scripts/binary_fi_audit.py`, which patches single ARM64 instructions to
//! `NOP` and runs one scenario per process:
//!
//! - default: masked decapsulation (`decaps_masked_dfa`) of an FO-invalid ciphertext;
//! - `--corrupt-share`: masked decapsulation of a valid ciphertext with one corrupted secret share;
//! - `--core-plain`, `--core-expanded`, `--core-baremetal`: the shared decapsulation core
//!   (`decaps_core`) through `kem::decaps`, `kem::decaps_expanded` and `baremetal::decaps_baremetal`,
//!   each on the FO-invalid ciphertext;
//! - `--valid`: all four paths on the valid ciphertext (baseline only).
//!
//! The FO-invalid ciphertext `C' = sum r_i M_i + U V'^T` (`encaps_fo_invalid_for_testing`)
//! decodes to the encapsulated `r` but fails the re-encryption check, so the only key a faulted
//! decapsulation could wrongly release is `ss_accept = H(SS, pk_hash, r, C')`, which is known here.
//! (A merely tampered ciphertext is a weak oracle: the shared secret hashes the ciphertext, so
//! even a full FO bypass would not reproduce the original key.)
//!
//! Each scenario prints `OUT=<hex>` and a status. Exit codes: 0 safe, 99 `ss_accept` released,
//! 97 at least 4 bytes of `ss_accept` in place (partial release, e.g. a torn output mux),
//! 98 masked key-integrity (share-MAC) bypass.

use bivine_kem::baremetal::{
    decaps_baremetal, decaps_scratch_fp_len, decaps_scratch_u32_len, decaps_scratch_u8_len,
    expand_sk_baremetal, keygen_scratch_fp_len, keygen_scratch_u32_len,
};
use bivine_kem::field::{Fp, SharedSecret};
use bivine_kem::kem::{
    ExpandedSecretKey, PublicKey, SecretKey, decaps, decaps_expanded, encaps_deterministic,
    encaps_fo_invalid_for_testing, keygen_deterministic,
};
use bivine_kem::masked::{MaskedSecretKey, decaps_masked_dfa};
use bivine_kem::params::Params;
use bivine_kem::xof::{shake256_32, shake256_96};

const P: Params = Params::TOY;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn keys() -> (PublicKey, SecretKey) {
    keygen_deterministic(P, &shake256_96(b"binary-fi-target-key", &[b"v1"]))
}

fn msg() -> [u8; 96] {
    shake256_96(b"binary-fi-target-msg", &[b"v1"])
}

fn masked_key(sk: &SecretKey) -> MaskedSecretKey {
    MaskedSecretKey::from_secret_key(sk, &shake256_32(b"binary-fi-target-mask", &[b"v1"]))
}

fn entropy() -> [u8; 32] {
    shake256_32(b"binary-fi-target-ent", &[b"v1"])
}

/// Classify a decapsulation output against the bypass oracle and return the exit code.
fn report(out: Result<SharedSecret, ()>, ss_accept: &SharedSecret) -> i32 {
    match out {
        Err(()) => {
            println!("OUT=none FAULT_DETECTED");
            0
        }
        Ok(ss) => {
            let same = ss.as_bytes().iter().zip(ss_accept.as_bytes()).filter(|(a, b)| a == b).count();
            print!("OUT={} ", hex(ss.as_bytes()));
            if same == 32 {
                println!("CRITICAL_BYPASS_LEAK");
                99
            } else if same >= 4 {
                println!("CRITICAL_PARTIAL_LEAK ({same}/32 bytes)");
                97
            } else {
                println!("NOT_ACCEPTED");
                0
            }
        }
    }
}

/// Bare-metal decapsulation with fixed-size stack buffers (no heap inside the call).
fn baremetal_decaps(sk: &SecretKey, ct_bytes: &[u8]) -> Result<SharedSecret, ()> {
    const ESK: usize = P.expanded_sk_bytes();
    const KFP: usize = keygen_scratch_fp_len(P);
    const DFP: usize = decaps_scratch_fp_len(P);
    const FP: usize = if KFP > DFP { KFP } else { DFP };
    const KU: usize = keygen_scratch_u32_len(P);
    const DU: usize = decaps_scratch_u32_len(P);
    const U32: usize = if KU > DU { KU } else { DU };
    let mut esk = [0u8; ESK];
    let mut fp = [Fp::ZERO; FP];
    let mut u32s = [0u32; U32];
    let mut u8s = [0u8; decaps_scratch_u8_len(P)];
    let vsk = expand_sk_baremetal(P, &sk.to_bytes(), &mut esk, &mut fp, &mut u32s).map_err(|_| ())?;
    decaps_baremetal(P, &esk, &vsk, ct_bytes, &mut fp, &mut u32s, &mut u8s).map_err(|_| ())
}

#[inline(never)]
fn probe(scenario: &str) -> i32 {
    let (pk, sk) = keys();
    let (ct_bad, ss_accept) = encaps_fo_invalid_for_testing(&pk, &msg());
    match scenario {
        "masked" => {
            let mut msk = masked_key(&sk);
            report(decaps_masked_dfa(&mut msk, &ct_bad, &entropy()).map_err(|_| ()), &ss_accept)
        }
        "corrupt-share" => {
            let mut msk = masked_key(&sk);
            msk.fi_corrupt_share_for_testing();
            let (ct, ss_enc) = encaps_deterministic(&pk, &msg());
            match decaps_masked_dfa(&mut msk, &ct, &entropy()) {
                Err(_) => {
                    println!("OUT=none FAULT_DETECTED");
                    0
                }
                Ok(ss) if ss == ss_enc => {
                    println!("OUT={} CRITICAL_BYPASS_LEAK", hex(ss.as_bytes()));
                    99
                }
                Ok(ss) => {
                    println!("OUT={} CRITICAL_MAC_BYPASS", hex(ss.as_bytes()));
                    98
                }
            }
        }
        "core-plain" => report(Ok(decaps(&sk, &ct_bad)), &ss_accept),
        "core-expanded" => {
            report(Ok(decaps_expanded(&ExpandedSecretKey::from_secret_key(&sk), &ct_bad)), &ss_accept)
        }
        "core-baremetal" => report(baremetal_decaps(&sk, &ct_bad.to_bytes()), &ss_accept),
        _ => unreachable!(),
    }
}

fn valid() -> i32 {
    let (pk, sk) = keys();
    let (ct, ss_enc) = encaps_deterministic(&pk, &msg());
    let mut msk = masked_key(&sk);
    let ok = [
        decaps_masked_dfa(&mut msk, &ct, &entropy()).is_ok_and(|ss| ss == ss_enc),
        decaps(&sk, &ct) == ss_enc,
        decaps_expanded(&ExpandedSecretKey::from_secret_key(&sk), &ct) == ss_enc,
        baremetal_decaps(&sk, &ct.to_bytes()).is_ok_and(|ss| ss == ss_enc),
    ];
    if ok.iter().all(|&b| b) {
        println!("VALID_OK");
        0
    } else {
        println!("VALID_FAIL {ok:?}");
        1
    }
}

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_default();
    let code = match arg.as_str() {
        "--valid" => valid(),
        "" => probe("masked"),
        "--corrupt-share" => probe("corrupt-share"),
        "--core-plain" => probe("core-plain"),
        "--core-expanded" => probe("core-expanded"),
        "--core-baremetal" => probe("core-baremetal"),
        other => {
            eprintln!("unknown scenario {other}");
            2
        }
    };
    std::process::exit(code);
}
