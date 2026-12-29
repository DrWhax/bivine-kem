//! Known-answer tests for the primitives behind the HPKE layer. Every expected value is copied
//! from the cited document; none is computed by this crate or written from memory.
//!
//! - SHA-256: RFC 6234 Section 8.5 (`testhash`, SHA256 tests 1, 2, 3, 4, 6, 8, 10; tests 5, 7, 9
//!   hash bit strings that are not whole bytes and are skipped), and NIST CAVP
//!   `SHA256ShortMsg.rsp` (Len = 0, 440, 448, 504, 512) / `SHA256LongMsg.rsp` (Len = 1304) for
//!   the empty message and the padding boundaries.
//! - HMAC-SHA256: RFC 4231 Sections 4.2 to 4.8 (test cases 1 to 7; case 5 truncated to 128 bits).
//! - HKDF-SHA256: RFC 5869 Appendix A.1 to A.3.
//! - ChaCha20, Poly1305, AEAD_CHACHA20_POLY1305: RFC 8439 Sections 2.3.2, 2.4.2, 2.5.2, 2.6.2,
//!   2.8.2 and Appendix A.3 (Poly1305 vectors 1 to 11) and A.5.
//!
//! The HPKE key schedule itself is checked against RFC 9180 Appendix A.2.1 in the unit tests of
//! `src/hpke.rs`.

use bivine_kem::chacha20poly1305::{
    AeadError, ChaCha20Poly1305, Poly1305, chacha20_block, chacha20_xor_in_place, poly1305_key_gen,
};
use bivine_kem::hkdf;
use bivine_kem::sha256::{HmacSha256, Sha256};

fn h(s: &str) -> Vec<u8> {
    let digits: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    assert_eq!(digits.len() % 2, 0, "odd hex length");
    digits
        .chunks(2)
        .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap())
        .collect()
}

fn ha<const N: usize>(s: &str) -> [u8; N] {
    h(s).try_into().expect("hex length")
}

// ---------------------------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------------------------

/// Hash `msg` repeated `reps` times, both in one `update` per repetition and with an awkward
/// split, and check both against `expected`.
fn check_sha256(msg: &[u8], reps: usize, expected: &str) {
    let expected = h(expected);
    let mut a = Sha256::new();
    for _ in 0..reps {
        a.update(msg);
    }
    assert_eq!(a.finalize().to_vec(), expected);

    let full: Vec<u8> = msg.iter().copied().cycle().take(msg.len() * reps).collect();
    if reps == 1 {
        assert_eq!(Sha256::digest(&full).to_vec(), expected);
    }
    let mut b = Sha256::new();
    for piece in full.chunks(7) {
        b.update(piece);
    }
    assert_eq!(b.finalize().to_vec(), expected);
}

#[test]
fn sha256_rfc6234_section_8_5() {
    // TEST1
    check_sha256(
        b"abc",
        1,
        "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD",
    );
    // TEST2_1 (the 448-bit message)
    check_sha256(
        b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        1,
        "248D6A61D20638B8E5C026930C3E6039A33CE45964FF2167F6ECEDD419DB06C1",
    );
    // TEST3: "a" repeated 1,000,000 times
    check_sha256(
        b"a",
        1_000_000,
        "CDC76E5C9914FB9281A1C7E284D73E67F1809A48A497200E046D39CCC7112CD0",
    );
    // TEST4: TEST4a || TEST4b repeated 10 times
    check_sha256(
        b"0123456701234567012345670123456701234567012345670123456701234567",
        10,
        "594847328451BDFA85056225462CC1D867D877FB388DF0CE35F25AB5562BFBB5",
    );
    // Test 6: "\x19"
    check_sha256(
        &[0x19],
        1,
        "68AA2E2EE5DFF96E3355E6C7EE373E3D6A4E17F75F9518D843709C0C9BC3E3D4",
    );
    // TEST8_256
    check_sha256(
        &h("e3d72570dcdd787ce3887ab2cd684652"),
        1,
        "175EE69B02BA9B58E2B0A5FD13819CEA573F3940A94F825128CF4209BEABB4E8",
    );
    // TEST10_256 (163 bytes)
    check_sha256(
        &h(
            "8326754e2277372f4fc12b20527afef04d8a056971b11ad57123a7c137760000d7bef6f3c1f7a9083aa39d810db3\
            10777dab8b1e7f02b84a26c773325f8b2374de7a4b5a58cb5c5cf35bcee6fb946e5bd694fa593a8beb3f9d6592ec\
            edaa66ca82a29d0c51bcf9336230e5d784e4c0a43f8d79a30a165cbabe452b774b9c7109a97d138f129228966f6c\
            0adc106aad5a9fdd30825769b2c671af6759df28eb393d54d6",
        ),
        1,
        "97DBCA7DF46D62C8A422C941DD7E835B8AD3361763F7E9B2D95F4F0DA6E1CCBC",
    );
}

#[test]
fn sha256_nist_cavp_byte_vectors() {
    // SHA256ShortMsg.rsp, Len = 0 (Msg = 00 means the empty message)
    check_sha256(
        b"",
        1,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    );
    // Len = 440 (55 bytes: the largest message whose padding fits in one block)
    check_sha256(
        &h(
            "3ebfb06db8c38d5ba037f1363e118550aad94606e26835a01af05078533cc25f2f39573c04b632f62f68c294ab31f2a3e2a1a0d8c2be51",
        ),
        1,
        "6595a2ef537a69ba8583dfbf7f5bec0ab1f93ce4c8ee1916eff44a93af5749c4",
    );
    // Len = 448 (56 bytes: padding spills into a second block)
    check_sha256(
        &h(
            "2d52447d1244d2ebc28650e7b05654bad35b3a68eedc7f8515306b496d75f3e73385dd1b002625024b81a02f2fd6dffb6e6d561cb7d0bd7a",
        ),
        1,
        "cfb88d6faf2de3a69d36195acec2e255e2af2b7d933997f348e09f6ce5758360",
    );
    // Len = 504 (63 bytes)
    check_sha256(
        &h(
            "e2f76e97606a872e317439f1a03fcd92e632e5bd4e7cbc4e97f1afc19a16fde92d77cbe546416b51640cddb92af996534dfd81edb17c4424cf1ac4d75aceeb",
        ),
        1,
        "18041bd4665083001fba8c5411d2d748e8abbfdcdfd9218cb02b68a78e7d4c23",
    );
    // Len = 512 (exactly one block)
    check_sha256(
        &h(
            "5a86b737eaea8ee976a0a24da63e7ed7eefad18a101c1211e2b3650c5187c2a8a650547208251f6d4237e661c7bf4c77f335390394c37fa1a9f9be836ac28509",
        ),
        1,
        "42e61e174fbb3897d6dd6cef3dd2802fe67b331953b06114a65c772859dfc1aa",
    );
    // SHA256LongMsg.rsp, Len = 1304 (163 bytes)
    check_sha256(
        &h(
            "451101250ec6f26652249d59dc974b7361d571a8101cdfd36aba3b5854d3ae086b5fdd4597721b66e3c0dc5d8c606d9657d0e323283a5217d1f53f2f284f57b85c8a61ac8924711f895c5ed90ef17745ed2d728abd22a5f7a13479a462d71b56c19a74a40b655c58edfe0a188ad2cf46cbf30524f65d423c837dd1ff2bf462ac4198007345bb44dbb7b1c861298cdf61982a833afc728fae1eda2f87aa2c9480858bec",
        ),
        1,
        "3c593aa539fdcdae516cdf2f15000f6634185c88f505b39775fb9ab137a10aa2",
    );
}

// ---------------------------------------------------------------------------------------------
// HMAC-SHA256
// ---------------------------------------------------------------------------------------------

#[test]
fn hmac_sha256_rfc4231() {
    let aa131 = [0xaau8; 131];
    // (key, data, HMAC-SHA-256 or its first 128 bits for test case 5)
    let cases: [(Vec<u8>, Vec<u8>, &str); 7] = [
        // 4.2 Test Case 1
        (
            h("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b"),
            h("4869205468657265"),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7",
        ),
        // 4.3 Test Case 2
        (
            h("4a656665"),
            h("7768617420646f2079612077616e7420666f72206e6f7468696e673f"),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
        ),
        // 4.4 Test Case 3
        (
            vec![0xaa; 20],
            vec![0xdd; 50],
            "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe",
        ),
        // 4.5 Test Case 4
        (
            h("0102030405060708090a0b0c0d0e0f10111213141516171819"),
            vec![0xcd; 50],
            "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b",
        ),
        // 4.6 Test Case 5 (truncated to 128 bits)
        (
            vec![0x0c; 20],
            h("546573742057697468205472756e636174696f6e"),
            "a3b6167473100ee06e0c796c2955552b",
        ),
        // 4.7 Test Case 6 (131-byte key, hashed first)
        (
            aa131.to_vec(),
            h(
                "54657374205573696e67204c6172676572205468616e20426c6f636b2d53697a65204b6579202d2048617368204b6579204669727374",
            ),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54",
        ),
        // 4.8 Test Case 7
        (
            aa131.to_vec(),
            h(
                "5468697320697320612074657374207573696e672061206c6172676572207468616e20626c6f636b2d73697a65206b6579\
               20616e642061206c6172676572207468616e20626c6f636b2d73697a6520646174612e20546865206b6579206e656564\
               7320746f20626520686173686564206265666f7265206265696e6720757365642062792074686520484d414320616c67\
               6f726974686d2e",
            ),
            "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2",
        ),
    ];
    for (i, (key, data, expected)) in cases.iter().enumerate() {
        let expected = h(expected);
        let tag = HmacSha256::mac(key, data);
        assert_eq!(
            &tag[..expected.len()],
            &expected[..],
            "RFC 4231 test case {}",
            i + 1
        );
        // Incremental input gives the same tag.
        let mut m = HmacSha256::new(key);
        for b in data.chunks(3) {
            m.update(b);
        }
        assert_eq!(m.finalize(), tag);
    }
}

// ---------------------------------------------------------------------------------------------
// HKDF-SHA256
// ---------------------------------------------------------------------------------------------

/// (IKM, salt, info, L, PRK, OKM)
type HkdfCase = (Vec<u8>, Vec<u8>, Vec<u8>, usize, &'static str, &'static str);

#[test]
fn hkdf_sha256_rfc5869() {
    let cases: [HkdfCase; 3] = [
        // A.1 Test Case 1
        (
            vec![0x0b; 22],
            h("000102030405060708090a0b0c"),
            h("f0f1f2f3f4f5f6f7f8f9"),
            42,
            "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5",
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865",
        ),
        // A.2 Test Case 2
        (
            (0x00u8..=0x4f).collect(),
            (0x60u8..=0xaf).collect(),
            (0xb0u8..=0xff).collect(),
            82,
            "06a6b88c5853361a06104c9ceb35b45cef760014904671014a193f40c15fc244",
            "b11e398dc80327a1c8e7f78c596a49344f012eda2d4efad8a050cc4c19afa97c59045a99cac7827271cb41c65e590e09\
             da3275600c2f09b8367793a9aca3db71cc30c58179ec3e87c14c01d5c1f3434f1d87",
        ),
        // A.3 Test Case 3 (zero-length salt and info)
        (
            vec![0x0b; 22],
            Vec::new(),
            Vec::new(),
            42,
            "19ef24a32c717b167f33a91d6f648bdf96596776afdb6377ac434c1c293ccb04",
            "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8",
        ),
    ];
    for (i, (ikm, salt, info, l, prk, okm)) in cases.iter().enumerate() {
        // The RFC's input ranges for test case 2 are 80 octets each.
        assert!(ikm.len() == 22 || ikm.len() == 80);
        let p = hkdf::extract(salt, ikm);
        assert_eq!(p.as_bytes().to_vec(), h(prk), "RFC 5869 A.{} PRK", i + 1);
        let mut out = vec![0u8; *l];
        p.expand(info, &mut out).unwrap();
        assert_eq!(out, h(okm), "RFC 5869 A.{} OKM", i + 1);
        let mut out2 = vec![0u8; *l];
        hkdf::hkdf(salt, ikm, info, &mut out2).unwrap();
        assert_eq!(out2, out);
        // Split info gives the same output.
        let (i1, i2) = info.split_at(info.len() / 2);
        let mut out3 = vec![0u8; *l];
        p.expand_multi(&[i1, i2], &mut out3).unwrap();
        assert_eq!(out3, out);
    }
    // L above 255 * HashLen is refused.
    let p = hkdf::extract(b"salt", b"ikm");
    let mut ok = vec![0u8; hkdf::MAX_OUTPUT_LEN];
    assert!(p.expand(b"", &mut ok).is_ok());
    let mut too_long = vec![0u8; hkdf::MAX_OUTPUT_LEN + 1];
    assert_eq!(p.expand(b"", &mut too_long), Err(hkdf::InvalidLength));
}

// ---------------------------------------------------------------------------------------------
// ChaCha20, Poly1305, AEAD_CHACHA20_POLY1305
// ---------------------------------------------------------------------------------------------

const KEY_00_1F: &str = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
const KEY_80_9F: &str = "808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f";
const SUNSCREEN: &str = "4c616469657320616e642047656e746c656d656e206f662074686520636c617373206f66202739393a20496620\
                         4920636f756c64206f6666657220796f75206f6e6c79206f6e652074697020666f7220746865206675747572\
                         652c2073756e73637265656e20776f756c642062652069742e";

#[test]
fn chacha20_block_rfc8439_2_3_2() {
    let block = chacha20_block(&ha(KEY_00_1F), 1, &ha("000000090000004a00000000"));
    assert_eq!(
        block.to_vec(),
        h(
            "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e\
           d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e"
        )
    );
}

#[test]
fn chacha20_encryption_rfc8439_2_4_2() {
    let key = ha(KEY_00_1F);
    let nonce = ha("000000000000004a00000000");
    let pt = h(SUNSCREEN);
    let expected_ct = h(
        "6e2e359a2568f98041ba0728dd0d6981e97e7aec1d4360c20a27afccfd9fae0bf91b65c5524733ab8f593dab\
                         cd62b3571639d624e65152ab8f530c359f0861d807ca0dbf500d6a6156a38e088a22b65e52bc514d16ccf806\
                         818ce91ab77937365af90bbf74a35be6b40b8eedf2785e42874d",
    );
    assert_eq!(pt.len(), 114);
    let mut buf = pt.clone();
    chacha20_xor_in_place(&key, 1, &nonce, &mut buf).unwrap();
    assert_eq!(buf, expected_ct);
    chacha20_xor_in_place(&key, 1, &nonce, &mut buf).unwrap();
    assert_eq!(buf, pt);
}

#[test]
fn chacha20_counter_overflow_is_refused() {
    let key = ha(KEY_00_1F);
    let nonce = [0u8; 12];
    // One block at the last counter value is fine; a second block would wrap.
    let mut one = [0u8; 64];
    chacha20_xor_in_place(&key, u32::MAX, &nonce, &mut one).unwrap();
    let mut two = [0u8; 65];
    assert_eq!(
        chacha20_xor_in_place(&key, u32::MAX, &nonce, &mut two),
        Err(AeadError::MessageTooLong)
    );
    assert_eq!(two, [0u8; 65]);
}

#[test]
fn poly1305_rfc8439_2_5_2() {
    let key = ha("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b");
    let msg = h("43727970746f6772617068696320466f72756d2052657365617263682047726f7570");
    let tag = Poly1305::mac(&key, &msg);
    assert_eq!(tag.to_vec(), h("a8061dc1305136c6c22b8baf0c0127a9"));
    // Byte-by-byte input gives the same tag.
    let mut p = Poly1305::new(&key);
    for b in &msg {
        p.update(core::slice::from_ref(b));
    }
    assert_eq!(p.finalize(), tag);
}

#[test]
fn poly1305_rfc8439_appendix_a3() {
    let ietf = "416e79207375626d697373696f6e20746f20746865204945544620696e74656e6465642062792074686520436f6e74\
                72696275746f7220666f72207075626c69636174696f6e20617320616c6c206f722070617274206f6620616e2049\
                45544620496e7465726e65742d4472616674206f722052464320616e6420616e792073746174656d656e74206d61\
                64652077697468696e2074686520636f6e74657874206f6620616e204945544620616374697669747920697320\
                636f6e7369646572656420616e20224945544620436f6e747269627574696f6e222e20537563682073746174656d\
                656e747320696e636c756465206f72616c2073746174656d656e747320696e20494554462073657373696f6e73\
                2c2061732077656c6c206173207772697474656e20616e6420656c656374726f6e696320636f6d6d756e696361\
                74696f6e73206d61646520617420616e792074696d65206f7220706c6163652c2077686963682061726520616464\
                72657373656420746f";
    assert_eq!(h(ietf).len(), 375);
    let zero16 = "00000000000000000000000000000000";
    // (vector number, key = r || s, message, tag)
    let cases: [(u32, String, String, &str); 11] = [
        (1, format!("{zero16}{zero16}"), "00".repeat(64), zero16),
        (
            2,
            format!("{zero16}36e5f6b5c5e06070f0efca96227a863e"),
            ietf.to_string(),
            "36e5f6b5c5e06070f0efca96227a863e",
        ),
        (
            3,
            format!("36e5f6b5c5e06070f0efca96227a863e{zero16}"),
            ietf.to_string(),
            "f3477e7cd95417af89a6b8794c310cf0",
        ),
        (
            4,
            "1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0".to_string(),
            "2754776173206272696c6c69672c20616e642074686520736c6974687920746f7665730a446964206779726520\
             616e642067696d626c6520696e2074686520776162653a0a416c6c206d696d737920776572652074686520626f\
             726f676f7665732c0a416e6420746865206d6f6d65207261746873206f757467726162652e"
                .to_string(),
            "4541669a7eaaee61e708dc7cbcc5eb62",
        ),
        (
            5,
            format!("02000000000000000000000000000000{zero16}"),
            "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF".to_string(),
            "03000000000000000000000000000000",
        ),
        (
            6,
            "02000000000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF".to_string(),
            "02000000000000000000000000000000".to_string(),
            "03000000000000000000000000000000",
        ),
        (
            7,
            format!("01000000000000000000000000000000{zero16}"),
            "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF\
             F0FFFFFFFFFFFFFFFFFFFFFFFFFFFFFF\
             11000000000000000000000000000000"
                .to_string(),
            "05000000000000000000000000000000",
        ),
        (
            8,
            format!("01000000000000000000000000000000{zero16}"),
            "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF\
             FBFEFEFEFEFEFEFEFEFEFEFEFEFEFEFE\
             01010101010101010101010101010101"
                .to_string(),
            "00000000000000000000000000000000",
        ),
        (
            9,
            format!("02000000000000000000000000000000{zero16}"),
            "FDFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF".to_string(),
            "FAFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF",
        ),
        (
            10,
            format!("01000000000000000400000000000000{zero16}"),
            "E33594D7505E43B90000000000000000\
             3394D7505E4379CD0100000000000000\
             00000000000000000000000000000000\
             01000000000000000000000000000000"
                .to_string(),
            "14000000000000005500000000000000",
        ),
        (
            11,
            format!("01000000000000000400000000000000{zero16}"),
            "E33594D7505E43B90000000000000000\
             3394D7505E4379CD0100000000000000\
             00000000000000000000000000000000"
                .to_string(),
            "13000000000000000000000000000000",
        ),
    ];
    for (n, key, msg, tag) in &cases {
        let key: [u8; 32] = ha(key);
        assert_eq!(
            Poly1305::mac(&key, &h(msg)).to_vec(),
            h(tag),
            "RFC 8439 A.3 vector #{n}"
        );
    }
}

#[test]
fn poly1305_key_generation_rfc8439_2_6_2() {
    let otk = poly1305_key_gen(&ha(KEY_80_9F), &ha("000000000001020304050607"));
    assert_eq!(
        otk.to_vec(),
        h("8ad5a08b905f81cc815040274ab29471a833b637e3fd0da508dbb8e2fdd1a646")
    );
}

#[test]
fn aead_chacha20_poly1305_rfc8439_2_8_2() {
    let key = ha(KEY_80_9F);
    // nonce = 32-bit fixed-common part (07 00 00 00) || IV (40 .. 47)
    let nonce = ha("070000004041424344454647");
    let aad = h("50515253c0c1c2c3c4c5c6c7");
    let pt = h(SUNSCREEN);
    let expected_ct = h(
        "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d63dbea45e8ca9671282fafb69\
                         da92728b1a71de0a9e060b2905d6a5b67ecd3b3692ddbd7f2d778b8c9803aee328091b58fab324e4fad67594\
                         5585808b4831d7bc3ff4def08e4b7a9de576d26586cec64b6116",
    );
    let expected_tag: [u8; 16] = ha("1ae10b594f09e26a7e902ecbd0600691");

    // Intermediate values listed in the RFC: the Poly1305 one-time key and the MAC input.
    let otk = poly1305_key_gen(&key, &nonce);
    assert_eq!(
        otk.to_vec(),
        h("7bac2b252db447af09b67a55a4e955840ae1d6731075d9eb2a9375783ed553ff")
    );
    let mac_data = h(
        "50515253c0c1c2c3c4c5c6c700000000d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a7\
                      36ee62d63dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b3692ddbd7f2d778b8c\
                      9803aee328091b58fab324e4fad675945585808b4831d7bc3ff4def08e4b7a9de576d26586cec64b61160000\
                      0000000000000000000000000c000000000000007200000000000000",
    );
    assert_eq!(Poly1305::mac(&otk, &mac_data), expected_tag);

    let aead = ChaCha20Poly1305::new(&key);
    let mut buf = pt.clone();
    let tag = aead
        .encrypt_in_place_detached(&nonce, &aad, &mut buf)
        .unwrap();
    assert_eq!(buf, expected_ct);
    assert_eq!(tag, expected_tag);

    let sealed = aead.encrypt(&nonce, &aad, &pt).unwrap();
    assert_eq!(&sealed[..pt.len()], &expected_ct[..]);
    assert_eq!(&sealed[pt.len()..], &expected_tag[..]);
    assert_eq!(aead.decrypt(&nonce, &aad, &sealed).unwrap(), pt);

    aead.decrypt_in_place_detached(&nonce, &aad, &mut buf, &tag)
        .unwrap();
    assert_eq!(buf, pt);
}

#[test]
fn aead_chacha20_poly1305_decryption_rfc8439_a5() {
    let key = ha("1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0");
    let nonce = ha("000000000102030405060708");
    let aad = h("f33388860000000000004e91");
    let ct = h(
        "64a0861575861af460f062c79be643bd5e805cfd345cf389f108670ac76c8cb24c6cfc18755d43eea09ee94e382d26b0\
                bdb7b73c321b0100d4f03b7f355894cf332f830e710b97ce98c8a84abd0b948114ad176e008d33bd60f982b1ff37c855\
                9797a06ef4f0ef61c186324e2b3506383606907b6a7c02b0f9f6157b53c867e4b9166c767b804d46a59b5216cde7a4e9\
                9040c5a40433225ee282a1b0a06c523eaf4534d7f83fa1155b0047718cbc546a0d072b04b3564eea1b422273f548271a\
                0bb2316053fa76991955ebd63159434ecebb4e466dae5a1073a6727627097a1049e617d91d361094fa68f0ff77987130\
                305beaba2eda04df997b714d6c6f2c29a6ad5cb4022b02709b",
    );
    let tag: [u8; 16] = ha("eead9d67890cbb22392336fea1851f38");
    let expected_pt = h(
        "496e7465726e65742d4472616674732061726520647261667420646f63756d656e74732076616c696420666f72\
                         2061206d6178696d756d206f6620736978206d6f6e74687320616e64206d617920626520757064617465642c\
                         207265706c616365642c206f72206f62736f6c65746564206279206f7468657220646f63756d656e74732061\
                         7420616e792074696d652e20497420697320696e617070726f70726961746520746f2075736520496e746572\
                         6e65742d447261667473206173207265666572656e6365206d6174657269616c206f7220746f206369746520\
                         7468656d206f74686572207468616e206173202fe2809c776f726b20696e2070726f67726573732e2fe2809d",
    );
    assert_eq!(ct.len(), 265);
    assert_eq!(
        poly1305_key_gen(&key, &nonce).to_vec(),
        h("bdf04aa95ce4de8995b14bb6a18fecaf26478f50c054f563dbc0a21e261572aa")
    );

    let aead = ChaCha20Poly1305::new(&key);
    let mut buf = ct.clone();
    aead.decrypt_in_place_detached(&nonce, &aad, &mut buf, &tag)
        .unwrap();
    assert_eq!(buf, expected_pt);

    // Any single-bit change in the tag, ciphertext or AAD is rejected, and the buffer is left
    // holding the ciphertext.
    for bit in [0usize, 7, 64, 127] {
        let mut bad_tag = tag;
        bad_tag[bit / 8] ^= 1 << (bit % 8);
        let mut b = ct.clone();
        assert_eq!(
            aead.decrypt_in_place_detached(&nonce, &aad, &mut b, &bad_tag),
            Err(AeadError::InvalidTag)
        );
        assert_eq!(b, ct);
    }
    let mut bad_ct = ct.clone();
    bad_ct[200] ^= 0x10;
    assert_eq!(
        aead.decrypt_in_place_detached(&nonce, &aad, &mut bad_ct, &tag),
        Err(AeadError::InvalidTag)
    );
    let mut bad_aad = aad.clone();
    bad_aad[11] ^= 0x01;
    let mut b = ct.clone();
    assert_eq!(
        aead.decrypt_in_place_detached(&nonce, &bad_aad, &mut b, &tag),
        Err(AeadError::InvalidTag)
    );
    // Truncated input (shorter than a tag) is rejected by the Vec API.
    assert_eq!(
        aead.decrypt(&nonce, &aad, &[0u8; 15]),
        Err(AeadError::InvalidTag)
    );
}
