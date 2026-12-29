//! Loop one operation at level 1 so that a sampling profiler sees only that operation.
//!
//! ```sh
//! cargo build --release --no-default-features --features std --example profile_target
//! ./target/release/examples/profile_target encaps 10 &  sample $! 9 -file /tmp/encaps.sample
//! python3 ../../bench/profile_attribution.py /tmp/encaps.sample 'squeeze|shake|solve|axpy'
//! ```
//!
//! Arguments: `encaps | decaps | masked` and a duration in seconds (default 10). On exit it prints
//! the number of calls and the mean time per call. Used for the profile in
//! `analysis/f256_evaluation.md` (Sections 3 and 4).

use std::time::Instant;

use bivine_kem::kem::{decaps, encaps_deterministic, keygen_deterministic};
use bivine_kem::masked::{MaskedSecretKey, decaps_masked_dfa};
use bivine_kem::params::Params;
use bivine_kem::xof::{shake256_32, shake256_96};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let op = args.get(1).map(String::as_str).unwrap_or("encaps");
    let secs: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let p = Params::BIVINE_128;
    let (pk, sk) = keygen_deterministic(p, &shake256_96(b"profile-target-key", &[]));
    let (ct, ss) = encaps_deterministic(&pk, &shake256_96(b"profile-target-msg", &[]));
    let mut msk = MaskedSecretKey::from_secret_key(&sk, &shake256_32(b"profile-target-mask", &[]));

    let start = Instant::now();
    let mut calls = 0u64;
    while start.elapsed().as_secs_f64() < secs {
        match op {
            "encaps" => {
                let m = shake256_96(b"profile-target-msg", &[&calls.to_le_bytes()]);
                let (c, k) = encaps_deterministic(&pk, &m);
                drop(std::hint::black_box((c, k)));
            }
            "decaps" => {
                assert_eq!(decaps(&sk, std::hint::black_box(&ct)), ss);
            }
            "masked" => {
                let e = shake256_32(b"profile-target-ent", &[&calls.to_le_bytes()]);
                assert!(decaps_masked_dfa(&mut msk, std::hint::black_box(&ct), &e).expect("no fault") == ss);
            }
            _ => panic!("usage: profile_target encaps|decaps|masked [seconds]"),
        }
        calls += 1;
    }
    let ms = start.elapsed().as_secs_f64() * 1e3 / calls as f64;
    println!("{} {op}: {calls} calls, {ms:.2} ms per call", p.name);
}
