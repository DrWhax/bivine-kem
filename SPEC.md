# BiVine-KEM v2 & BiVine-PKE v2 — Byte-Level Specification

**Version:** 2.0  
**Field:** $\mathbb{F}_{251}$ (`q = 251`, prime, 1 byte per element)  
**Design:** Zero-Structure Bipartite Oil-and-Vinegar Secret Subspace + MinRank KEM ($\mathsf{FO}^{\not\perp}$) & Cramer–Shoup KEM-DEM PKE  
**Reference Implementation:** [crates/bivine-kem/](crates/bivine-kem/) (Rust, pure `#![no_std]` zero-`alloc` `baremetal` API + `#![no_std] + alloc` / `std` / `parallel`, zero external dependencies)  
**Independent Reference:** [analysis/differential_test.py](analysis/differential_test.py) (Python 3)

---

## 1. Conventions & Finite Field Encoding

- **Byte Order:** All multi-byte integers (`u32`, `u64`) are encoded in **little-endian** (`LE32`, `LE64`).
- **Finite Field $\mathbb{F}_{251}$:** Elements are canonical integers in $\{0, 1, \dots, 250\}$, each serialized as a single unsigned byte `0x00..=0xFA`.
- **Strict Deserialization Rule:** Any input byte $\ge 251$ (`0xFB..=0xFF`) in a field-element position **MUST** be rejected (`None` / parse failure). Implementations **MUST NOT** silently reduce non-canonical input bytes modulo 251.
- **Matrix Layout:** An $m \times n$ matrix $A \in \mathbb{F}_{251}^{m \times n}$ is serialized in **row-major** order as $m \cdot n$ consecutive canonical bytes: entry $A_{i, j}$ ($0 \le i < m$, $0 \le j < n$) sits at byte offset $i \cdot n + j$.
- **XOF Primitives:** Standard NIST FIPS-202 `SHAKE128` (rate 168 bytes, domain padding `0x1F ... 0x80`) and `SHAKE256` (rate 136 bytes, domain padding `0x1F ... 0x80`).

---

## 2. Parameter Sets

All production tiers satisfy $r = n / o = 3$, $v = n - o = 2o$, even $K \le v$ (exact multiples of 4 for 4-way SIMD SHAKE128), and $t = 3 \le o - r_E$.

| Parameter Set | `id` (`u8`) | $o$ | $n$ | $v$ | $K$ | $r_E$ | `pk_bytes` | `sk_bytes` | `masked_sk_bytes` | `ct_bytes` | DFR | Min PQ (Cons / Std) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BiVine-Toy`** *(test only)* | `0x00` | 10 | 30 | 20 | 20 | 6 | 2,033 B | 2,466 B | 3,794 B | 900 B | $< 2^{-79.7}$ | 30.7 / 35.1 bits *(INSECURE)* |
| **`BiVine-KEM-128`** (L1) | `0x01` | 46 | 138 | 92 | 88 | 38 | 186,241 B *(181.9 KB)* | 194,738 B | 213,634 B | 19,044 B *(18.6 KB)* | $< 2^{-143.5}$ | **132.5** / 139.0 bits |
| **`BiVine-KEM-192`** (L3) | `0x03` | 68 | 204 | 136 | 132 | 59 | 610,401 B *(596.1 KB)* | 628,930 B | 668,770 B | 41,616 B *(40.6 KB)* | $< 2^{-159.4}$ | **196.2** / 203.3 bits |
| **`BiVine-KEM-256`** (L5) | `0x05` | 90 | 270 | 180 | 180 | 79 | 1,458,033 B *(1,423.9 KB)* | 1,490,466 B | 1,558,994 B | 72,900 B *(71.2 KB)* | $< 2^{-191.3}$ | **259.7** / 267.2 bits |

*Min PQ bounds reflect Double-KKM Support-Minors + Block-Lanczos ($2M$ SpMVs); under Stacked-$\mathbf{W}_{\bar{S}}$ Rectangular-MM (ADWXXZ-25) + $1M$ BW, bounds are `132.1 / 195.9 / 259.4 bits` (`+3.2..+3.5 bits` above NIST even at $\alpha \ge 0.578$).*

Size formulas:
- `pk_bytes = 1 + 32 + K * o * o`
- `ct_bytes = n * n` (pure single-matrix ciphertext; zero auxiliary mask `d`)
- `sk_bytes = 1 + 2 * v * o + 32 + pk_bytes`
- `masked_sk_bytes = 1 + 6 * v * o + 96 + 8 * v + 24 * o + 64 + pk_bytes` *(3-share 2nd-order $2$-SNI)*

---

## 3. Domain Separation Registry

Every XOF call absorbs its ASCII domain tag verbatim (no length prefix, no NUL terminator) followed immediately by the listed byte fields:

| Tag (ASCII) | XOF | Input Format | Output / Purpose |
|---|---|---|---|
| `"BiVine-KEYGEN"` | `SHAKE256` | `tag \|\| id(1B) \|\| seed(32B)` | `pk_seed(32B)`, `s_rej(32B)`, `S_L`, `S_R` |
| `"BiVine2-PUB"` | `SHAKE128` | `tag \|\| id(1B) \|\| pk_seed(32B) \|\| LE32(idx)` | Public blocks `(L_idx, P_idx, Q_idx)` |
| `"BiVine-PKHASH"` | `SHAKE256` | `tag \|\| pk_bytes` | 32-byte `pk_hash` |
| `"BiVine2-R"` | `SHAKE256` | `tag \|\| id(1B) \|\| pk_hash(32B) \|\| m(32B)` | Message vector `r ∈ F_251^K` |
| `"BiVine2-E"` | `SHAKE256` | `tag \|\| id(1B) \|\| pk_hash(32B) \|\| r_bytes(K B)` | Noise factors `(U, V) ∈ (F_251^{n × r_E})^2` |
| `"BiVine2-SS"` | `SHAKE256` | `tag \|\| id(1B) \|\| pk_hash(32B) \|\| r_bytes(K B) \|\| C_bytes(n^2 B)` | 32-byte shared secret `ss` |
| `"BiVine2-REJ"` | `SHAKE256` | `tag \|\| id(1B) \|\| pk_hash(32B) \|\| s_rej(32B) \|\| C_bytes(n^2 B)` | 32-byte implicit rejection key `ss_rej` |
| `"BiVine-DEM"` | `SHAKE256` | `tag \|\| id(1B) \|\| pk_hash(32B) \|\| ss(32B) \|\| LE64(\|ct\|) \|\| ct` | `k_enc(32B) \|\| k_mac(32B)` |
| `"BiVine-STREAM"` | `SHAKE256` | `tag \|\| k_enc(32B)` | `\|plaintext\|`-byte XOR keystream |
| `"BiVine-MAC"` | `SHAKE256` | `tag \|\| id(1B) \|\| pk_hash(32B) \|\| k_mac(32B) \|\| LE64(\|ct\|) \|\| ct \|\| LE64(\|aad\|) \|\| aad \|\| LE64(\|body\|) \|\| body` | 32-byte PKE MAC tag |
| `"BiVine2-MASK-CALL-SEED"` | `SHAKE256` | `tag \|\| id(1B) \|\| LE64(call_counter) \|\| fresh_entropy(32B)` | Per-call masked-decaps seed `call_seed`; `call_counter` is the per-key decaps counter (not serialized; restarts at 0 on reload unless restored with `advance_call_counter`, which never lowers it) |
| `"BiVine2-FAULT-REJ"` | `SHAKE256` | `tag \|\| id(1B) \|\| pk_hash(32B) \|\| call_seed(32B) \|\| C_bytes(n^2 B)` | Fault scramble inside `decaps_masked_dfa` and fallback key of the infallible masked wrappers on fault (same layout in both) |
| `"BiVine2-BM-SK-DIGEST"` | `SHAKE256` | `tag \|\| id(1B) \|\| S_L(v*o B) \|\| S_R(v*o B) \|\| s_rej(32B) \|\| pk_hash(32B)` | Digest bound into the bare-metal `ValidatedSecretKey` token; re-checked by `decaps_baremetal` |
| `"BiVine-MACA-COMMIT"` | `SHAKE256` | `tag \|\| pk_hash(32B) \|\| mac_a_l(4*v B) \|\| mac_a_r(4*v B)` | 32-byte `MaskedSecretKey.mac_a_commit` |
| `"BiVine-SREJ-MAC"` | `SHAKE256` | `tag \|\| pk_hash(32B) \|\| s_rej(32B)` | 32-byte `MaskedSecretKey.s_rej_commit` |
| `"BiVine-MASK3-INIT"` | `SHAKE256` | `tag \|\| id(1B) \|\| mask_seed(32B)` | Initial 3-share additive/Boolean shares & MAC matrices |
| `"BiVine-MASK3-REFRESH"` | `SHAKE256` | `tag \|\| id(1B) \|\| refresh_seed(32B)` | Per-call 3-mask $2$-SNI share & MAC-tag refresh |
| `"BiVine-MASK3-DECAPS"` | `SHAKE256` | `tag \|\| id(1B) \|\| call_seed(32B)` | Ephemeral `GL_o x GL_o` blinding and post-call share-refresh seed |
| `"BiVine-CFI-S1-MAC"` .. `"BiVine-CFI-S5-DUAL-CHK"` | `SHAKE256` | `S1 \|\| S2 \|\| S3 \|\| s3_progress \|\| S4 \|\| s4_progress \|\| S5`, where `s3_progress = 6 × LE64` (kernel vectors lifted per share, right then left: expected `t` each) and `s4_progress = 4 × LE64` (zero-check lanes: branch 1 pass A, pass B, branch 2 pass A, pass B; expected `n^2` each) | 3-share masked infective CFI rolling state sponge; compared against the tag computed from the expected counts |
| `"BiVine-ISW-MASK0"` / `"BiVine-ISW-MASK1"` | `SHAKE256` | `tag \|\| id(1B) \|\| seed(32B) \|\| lane(0x00 or 0x01)` | 2-way buffered ISW gadget mask PRNG; `seed = call_seed` in decapsulation, the caller's `fresh_entropy` in `MaskedSecretKey::from_bytes` |

---

## 4. Field Sampling Algorithms (Normative for Bit-Exactness)

### 4.1 Public Rejection Sampling (`SamplePublicFp(xof, count)`)
Used ONLY for public matrix blocks `(L_i, P_i, Q_i)` (never for secrets):
```text
out = []
while len(out) < count:
    need = count - len(out)
    req  = min(256, need + (need >> 4) + 16)
    chunk = xof.squeeze(req)
    for byte b in chunk:
        if b < 251:
            out.append(b)
            if len(out) == count:
                break
return out
```
> **Note:** Because `chunk` is consumed strictly up to `len(out) == count`, **unused tail bytes inside `chunk` are discarded** before the next `SamplePublicFp` call on the same XOF stream! Implementers MUST replicate the exact `req = min(256, need + (need >> 4) + 16)` chunking rule for `(L_idx, P_idx, Q_idx)` to match the reference KATs bit-for-bit.

### 4.2 Constant-Time Secret Sampling (`SampleSecretFp(xof, count)`)
Used for ALL secret values (`S_L`, `S_R`, `r`, `U`, `V`, masks):
```text
out = []
for j in 0 .. count:
    w = LE64(xof.squeeze(8))
    out.append(w mod 251)   // constant-time Barrett fold; TV bias < 2^-56 per element
return out
```

---

## 5. Wire Formats

### 5.1 Public Key (`pk_bytes = 1 + 32 + K * o * o`)
```text
[ id (1B) || pk_seed (32B) || R_0 (o*o B) || R_1 (o*o B) || ... || R_{K-1} (o*o B) ]
```
Every `R_idx` is stored row-major, canonical bytes `< 251`.

### 5.2 Secret Key (`sk_bytes = 1 + 2 * v * o + 32 + pk_bytes`)
```text
[ id (1B) || S_L (v*o B) || S_R (v*o B) || s_rej (32B) || pk_bytes ]
```
On deserialization, implementations **MUST** validate `params`, length, `id`, canonical bytes `< 251`, and full bipartite trapdoor consistency `R_idx == -((S_L^T L_idx + Q_idx) S_R + S_L^T P_idx)` for **every** `idx ∈ 0..K`.

### 5.3 2nd-Order (3-Share, $2$-SNI) DPA-Masked & DFA-Authenticated Secret Key (`masked_sk_bytes`)
```text
[ id (1B)
  || s_l0 (v*o B) || s_l1 (v*o B) || s_l2 (v*o B)
  || s_r0 (v*o B) || s_r1 (v*o B) || s_r2 (v*o B)
  || s_rej0 (32B) || s_rej1 (32B) || s_rej2 (32B)
  || mac_a_l (4*v B) || mac_a_r (4*v B)
  || mac_t_l0..2 (3*4*o B) || mac_t_r0..2 (3*4*o B)
  || mac_a_commit (32B) || s_rej_commit (32B)
  || pk_bytes ]
```
On deserialization, implementations **MUST** check `rank(mac_a_l) == 4`, `rank(mac_a_r) == 4`, and 3-share homomorphic Share-MAC verification $\sum_{s=0}^2 (A S^{(s)} - T^{(s)}) = 0$ plus `mac_a_commit` and `s_rej_commit`.

### 5.4 KEM Ciphertext (`ct_bytes = n * n`)
```text
[ C (n*n B, row-major canonical F_251 bytes < 251) ]
```

### 5.5 PKE Ciphertext (`n*n + 32 + |body|`)
```text
[ kem_ct (n*n B) || tag (32B) || body (|plaintext| B) ]
```

---

## 6. Algorithms

### 6.1 `ExpandPublicBlocks(params, pk_seed, idx)`
1. Initialize `xof = SHAKE128("BiVine2-PUB" || id || pk_seed || LE32(idx))`.
2. `L_idx = SamplePublicFp(xof, v * v)` ($v \times v$).
3. `P_idx = SamplePublicFp(xof, v * o)` ($v \times o$).
4. `Q_idx = SamplePublicFp(xof, o * v)` ($o \times v$).
5. Return `(L_idx, P_idx, Q_idx)`.

### 6.2 `KEM.KeyGen_Derand(params, seed)`
1. `xof = SHAKE256("BiVine-KEYGEN" || id || seed)`.
2. `pk_seed = xof.squeeze(32)`, `s_rej = xof.squeeze(32)`.
3. `S_L = SampleSecretFp(xof, v * o)` ($v \times o$), `S_R = SampleSecretFp(xof, v * o)` ($v \times o$).
4. For `idx = 0 .. K-1`:
   - `(L_idx, P_idx, Q_idx) = ExpandPublicBlocks(params, pk_seed, idx)`.
   - `R_idx = -((S_L^T · L_idx + Q_idx) · S_R + S_L^T · P_idx)` in $\mathbb{F}_{251}^{o \times o}$.
5. `pk = (id, pk_seed, R_0, ..., R_{K-1})`, `pk_hash = SHAKE256("BiVine-PKHASH" || pk_bytes, 32)`.
6. Return `(pk, sk = (S_L, S_R, s_rej, pk, pk_hash))`.

### 6.3 `KEM.Encaps_Derand(pk, m)`
1. `pk_hash = SHAKE256("BiVine-PKHASH" || pk_bytes, 32)`.
2. `r = SampleSecretFp(SHAKE256("BiVine2-R" || id || pk_hash || m), K)`.
3. `xof_e = SHAKE256("BiVine2-E" || id || pk_hash || r_bytes)`.
4. `U = SampleSecretFp(xof_e, n * r_E)` ($n \times r_E$), `V = SampleSecretFp(xof_e, n * r_E)` ($n \times r_E$).
5. `E = U · V^T` in $\mathbb{F}_{251}^{n \times n}$.
6. `C = E + Σ_{idx=0}^{K-1} r[idx] · M_idx`, where $M_{\text{idx}} = \begin{pmatrix} L_{\text{idx}} & P_{\text{idx}} \\ Q_{\text{idx}} & R_{\text{idx}} \end{pmatrix}$.
7. `ss = SHAKE256("BiVine2-SS" || id || pk_hash || r_bytes || C_bytes, 32)`.
8. Return `(ct = C, ss)`.

### 6.4 `KEM.Decaps(sk, C)` (Constant-Time Oblivious Dual-Branch $\mathsf{FO}^{\not\perp}$)
1. `ss_rej = SHAKE256("BiVine2-REJ" || id || pk_hash || s_rej || C_bytes, 32)`.
2. Compute $Y = O_L^T C O_R = (S_L^T C_{\text{top}} + C_{\text{bot}}) \binom{S_R}{I_o} \in \mathbb{F}_{251}^{o \times o}$.
3. **Branch 1 (Right Kernel):** Run constant-time fixed-schedule Gauss–Jordan to extract $t = 3$ right-kernel vectors $w_0, w_1, w_2 \in \ker(Y)$ (with flag `has1`: `nullity >= 1` in unmasked `Decaps`, or `nullity >= t = 3` in masked DPA-hardened `Decaps` to close the chosen-ciphertext `nullity == 1` consistency oracle; both accept identically on all valid ciphertexts since $o - r_E \ge 8 \ge 3$ on all production tiers). Lift $x_j = \binom{S_R w_j}{w_j} \in O_R$, assemble the $(3n \times K)$ system $[M_i x_j] \cdot \hat{r}_1 = [C x_j]$, and solve in constant time for `(\hat{r}_1, solve_ok1)`.
4. **Branch 2 (Left Kernel):** Unconditionally run the symmetric constant-time procedure on $Y^T$ for $z_0, z_1, z_2 \in \ker(Y^T)$ (`has2`), lift $y_j = \binom{S_L z_j}{z_j} \in O_L$, solve $[y_j^T M_i] \cdot \hat{r}_2 = [y_j^T C]$ for `(\hat{r}_2, solve_ok2)`.
5. **Constant-Time FO Re-Encryption Check (Both Branches):** For $b \in \{1, 2\}$, compute $\hat{E}_b = C - \sum_i \hat{r}_b[i] M_i$, re-derive $(U'_b, V'_b)$ from `"BiVine2-E" || id || pk_hash || r_hat_b`, set `fo_ok_b = ct_eq(U'_b (V'_b)^T, E_hat_b)`, and `ok_b = has_b & solve_ok_b & fo_ok_b`.
6. Constant-time select `r_sel = ct_select(r_hat_1, r_hat_2, ok_1)`, compute `ss_ok = SHAKE256("BiVine2-SS" || id || pk_hash || r_sel || C_bytes, 32)`, and return `ct_select(ss_ok, ss_rej, ok_1 | ok_2)`.

*Masked DPA/DFA implementation (`decaps_masked_dfa`):* Keeps all shares in **2nd-order (3-share, $2$-SNI)** representation end-to-end without unmasking `S_L`, `S_R`, `s_rej`, `Pi_r`/`Pi_l`, `solve_ok`, `r_hat`, `U'`, `V'`, `E'`, `fo_ok`, `ok_b`, or `ss_ok` — using Barthe-et-al. 3-mask refreshes, 3-share ISW masked RREF (`isw_simd_mac3`), division-free Fisher–Yates loop shuffling, 3-share `Pi_r`/`Pi_l` ISW projection + consistent dummy blending, share-wise right-blinding of the projected system by `B0 * B1` (two independent uniform `GL_K` matrices, never multiplied together) before it is unmasked — so the public `ap' = Pi*A*B0*B1` reveals only `rank(A)`, not `rowspace(A)`, when `A` is rank-deficient — 3-share-RHS Gauss–Jordan (`ct_solve_masked_rhs_3share`) followed by share-wise unblinding `r = B0*(B1*y)`, 64-way bitsliced 2-step mod-251 3-share A2B (`+5` overflow), 3-share Boolean-masked `Keccak-f[1600]` (`MaskedShake256`), 3-share Kogge–Stone `b2a_u64_mod251_3share`, 3-share ISW `U'V'^T - E_hat`, triple-encoded De Morgan FO checks, 5-stage 3-share infective CFI sponge, infective `late_mac`, and dual complementary 3-share `SecMux_32`. Bit-exact to unmasked `KEM.Decaps`.

### 6.5 `PKE.Encrypt_Derand(pk, plaintext, aad, m)` & `PKE.Decrypt(sk, pke_ct, aad)`
- **Encrypt:** `(kem_ct, ss) = KEM.Encaps_Derand(pk, m)`; `(k_enc, k_mac) = SHAKE256("BiVine-DEM" || id || pk_hash || ss || LE64(|kem_ct|) || kem_ct, 64)`; `body = plaintext ⊕ SHAKE256("BiVine-STREAM" || k_enc, |plaintext|)`; `tag = SHAKE256("BiVine-MAC" || id || pk_hash || k_mac || LE64(|kem_ct|) || kem_ct || LE64(|aad|) || aad || LE64(|body|) || body, 32)`. Output `(kem_ct, tag, body)`.
- **Decrypt:** `ss = KEM.Decaps(sk, kem_ct)`; derive `(k_enc, k_mac)` and `expected_tag`; if `ct_eq(tag, expected_tag)` return `Some(body ⊕ keystream)`, else `None`.

---

## 7. Normative Reference Test Vector (`BiVine-Toy`, v2)

For `params = BiVine-Toy` (`id = 0x00, o = 10, n = 30, K = 20, r_E = 6`), `seed = [0xA5; 32]`, `m = [0x5A; 32]`:
- `pk_hash` (`SHAKE256("BiVine-PKHASH" || pk_bytes, 32)`):  
  `54287e88f96670e02163414ccb36b1f8e766563aec2f4e4302027050d580ffff`
- `ct_hash` (`SHAKE256(ct_bytes, 32)`):  
  `dd0a05b9c75707dc67d49173c27353550428452a5ad5d051b564a1e6ae7e2bdd`
- `ss` (`SHAKE256("BiVine2-SS" || ... , 32)`):  
  `e358b3037927241c3a2824dff80698b634d938dc5c2c02c8a776a9dd12b0a37e`

Full deterministic KAT vectors for `BiVine-Toy`, `BiVine-KEM-128`, `BiVine-KEM-192`, and `BiVine-KEM-256` are archived in [crates/bivine-kem/kat/bivine_kem_kat.rsp](crates/bivine-kem/kat/bivine_kem_kat.rsp) and verified bit-for-bit by `cargo run --release --example gen_kat -- --verify` and `python3 analysis/differential_test.py`.
