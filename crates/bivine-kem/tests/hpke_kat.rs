//! Checks `kat/bivine_hpke_kat.txt` (written by `examples/gen_hpke_kat.rs`) through the public
//! HPKE API: key generation, SetupBaseS/R, Seal/Open at the listed sequence numbers and Export.
//! Toy and level 1 run here; `gen_hpke_kat -- --verify` covers all four sets bit for bit.
//! The file is embedded at compile time, so this also runs on targets without a filesystem.

use std::collections::HashMap;

use bivine_kem::hpke::{self, setup_base_r, setup_base_s_deterministic};
use bivine_kem::kem::keygen_deterministic;
use bivine_kem::params::Params;
use bivine_kem::xof::shake256_32;

const KAT: &str = include_str!("../kat/bivine_hpke_kat.txt");

struct Vector {
    fields: HashMap<String, String>,
    encryptions: Vec<HashMap<String, String>>,
    exports: Vec<HashMap<String, String>>,
}

fn unhex(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0, "odd hex length");
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn parse() -> HashMap<String, Vector> {
    let mut out = HashMap::new();
    for section in KAT.split("\n[").skip(1) {
        let (name, body) = section.split_once("]\n").expect("section header");
        let mut v = Vector { fields: HashMap::new(), encryptions: Vec::new(), exports: Vec::new() };
        for block in body.split("\n\n").filter(|b| !b.trim().is_empty()) {
            let kv: HashMap<String, String> = block
                .lines()
                .map(|l| {
                    let (k, val) = l.split_once(" = ").unwrap_or_else(|| (l.trim_end_matches(" ="), ""));
                    (k.trim().to_string(), val.trim().to_string())
                })
                .collect();
            if kv.contains_key("seq") {
                v.encryptions.push(kv);
            } else if kv.contains_key("exporter_context") {
                v.exports.push(kv);
            } else {
                v.fields.extend(kv);
            }
        }
        out.insert(name.to_string(), v);
    }
    out
}

fn check(params: Params, v: &Vector) {
    let f = |k: &str| unhex(&v.fields[k]);
    assert_eq!(v.fields["kem_id"], format!("{:04x}", hpke::kem_id(&params)));
    assert_eq!(f("info"), b"Ode on a Grecian Urn");

    let (pk, sk) = keygen_deterministic(params, &f("keygen_seed").try_into().unwrap());
    assert_eq!(&*sk.to_bytes(), f("skRm").as_slice(), "{}: skRm", params.name);
    let pk_bytes = pk.to_bytes();
    assert_eq!(pk_bytes.len().to_string(), v.fields["pkRm_len"]);
    assert_eq!(shake256_32(b"", &[&pk_bytes]).to_vec(), f("pkRm_shake256"), "{}: pkRm", params.name);
    if let Some(full) = v.fields.get("pkRm") {
        assert_eq!(pk_bytes, unhex(full));
    }

    let info = f("info");
    let (enc, mut sender) = setup_base_s_deterministic(&pk, &info, &f("encaps_seed").try_into().unwrap());
    let enc_bytes = enc.to_bytes();
    assert_eq!(shake256_32(b"", &[&enc_bytes]).to_vec(), f("enc_shake256"), "{}: enc", params.name);
    if let Some(full) = v.fields.get("enc") {
        assert_eq!(enc_bytes, unhex(full));
    }
    let mut recipient = setup_base_r(&enc, &sk, &info);

    let mut listed = v.encryptions.iter().peekable();
    let last: u64 = v.encryptions.last().unwrap()["seq"].parse().unwrap();
    for seq in 0..=last {
        let aad = format!("Count-{seq}");
        let pt = b"Beauty is truth, truth beauty";
        let ct = sender.seal(aad.as_bytes(), pt).unwrap();
        assert_eq!(&*recipient.open(aad.as_bytes(), &ct).unwrap(), pt);
        if listed.peek().is_some_and(|e| e["seq"] == seq.to_string()) {
            let e = listed.next().unwrap();
            assert_eq!(unhex(&e["aad"]), aad.as_bytes());
            assert_eq!(unhex(&e["pt"]), pt);
            assert_eq!(ct, unhex(&e["ct"]), "{}: ct at seq {seq}", params.name);
        }
    }
    assert!(listed.next().is_none());

    assert_eq!(v.exports.len(), 3);
    for e in &v.exports {
        let mut got = vec![0u8; e["L"].parse().unwrap()];
        sender.export(&unhex(&e["exporter_context"]), &mut got).unwrap();
        assert_eq!(got, unhex(&e["exported_value"]), "{}: export", params.name);
        let mut r = vec![0u8; got.len()];
        recipient.export(&unhex(&e["exporter_context"]), &mut r).unwrap();
        assert_eq!(r, got);
    }
}

#[test]
fn hpke_kat_file_has_all_sets() {
    let kat = parse();
    for p in [Params::TOY, Params::BIVINE_128, Params::BIVINE_192, Params::BIVINE_256] {
        let v = &kat[p.name];
        assert_eq!(v.encryptions.len(), 6, "{}", p.name);
        assert_eq!(v.fields["skRm"].len(), 2 * p.sk_bytes());
        assert_eq!(v.fields["enc_len"], p.ct_bytes().to_string());
    }
}

#[test]
fn hpke_kat_toy() {
    check(Params::TOY, &parse()[Params::TOY.name]);
}

#[test]
fn hpke_kat_level1() {
    check(Params::BIVINE_128, &parse()[Params::BIVINE_128.name]);
}
