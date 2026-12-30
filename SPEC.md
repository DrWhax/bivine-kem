# BiVine-KEM v3 and BiVine-PKE v3: Byte-Level Specification

| | |
|---|---|
| **Version** | 3.1 (not wire-compatible with 3.0: the field changed from $\mathbb{F}_{251}$ to $\mathbb{F}_{256}$; the parameter sets, sizes, wire layouts and domain tags are unchanged) |
| **Field** | $\mathbb{F}_{256} = \mathbb{F}_2[x]/(x^8+x^4+x^3+x+1)$ (`q = 256`, the AES field, one byte per element) |
| **Design** | KEM from a bipartite oil-and-vinegar secret subspace and MinRank, with the $\mathsf{FO}^{\not\perp}$ transform; PKE as HPKE (RFC 9180) base mode over the KEM |
| **Reference implementation** | [crates/bivine-kem/](crates/bivine-kem/) (Rust, no dependencies) |
| **Independent reference** | [analysis/differential_test.py](analysis/differential_test.py) (Python 3) |

The keywords **MUST** and **MUST NOT** are used as in RFC 2119. [paper/main.md](paper/main.md) explains the design and its security.

---

## 1. Conventions and Field Encoding

- **Byte order.** Multi-byte integers (`u32`, `u64`) are little-endian. `LE32(x)` and `LE64(x)` denote their encodings.
- **Field elements.** An element of $\mathbb{F}_{256}$ is a polynomial $\sum_{k=0}^{7} b_k x^k$ over $\mathbb{F}_2$, reduced modulo $x^8+x^4+x^3+x+1$ (`0x11B`). It is serialized as the byte $\sum_k b_k 2^k$. Addition is bytewise XOR; multiplication is the polynomial product reduced modulo `0x11B` (the AES `•` operation, so $\lbrace 57 \rbrace \bullet \lbrace 83 \rbrace = \lbrace c1 \rbrace$).
- **Decoding.** Every byte value `0x00` to `0xFF` is a valid field element; there is no non-canonical encoding. Decoders check only lengths and the parameter `id`.
- **Characteristic 2.** $-a = a$, so the formulas below have no signs; implementations **MAY** write subtraction as addition.
- **Matrices.** An $m \times n$ matrix $A$ is serialized in row-major order as $m \cdot n$ bytes. Entry $A_{i,j}$ ($0 \le i < m$, $0 \le j < n$) is at byte offset $i \cdot n + j$.
- **Hash functions.** `SHAKE128` (rate 168 bytes) and `SHAKE256` (rate 136 bytes) as defined in FIPS 202, with domain padding `0x1F ... 0x80`.
- **Notation.** `||` is byte concatenation. `x(nB)` means that field `x` is `n` bytes long.

---

## 2. Parameter Sets

### 2.1 Parameters and Sizes

All production parameter sets satisfy:

- $r = n / o = 3$ and $v = n - o = 2o$;
- $K \le v$. $K$ may be any value, including odd values: implementations that expand four public matrices at a time handle the remaining $K \bmod 4$ matrices one at a time;
- $t = 3 \le o - r_E$, where $t$ is the number of kernel vectors used in decapsulation;
- the design rule of Section 2.3.

**Table 1.** Parameters.

| Parameter set | `id` | $o$ | $n$ | $v$ | $K$ | $r_E$ | $o - r_E$ | NIST level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BiVine-Toy` (testing only, insecure) | `0x00` | 10 | 30 | 20 | 20 | 6 | 4 | — |
| `BiVine-KEM-128` | `0x01` | 52 | 156 | 104 | 101 | 40 | 12 | 1 |
| `BiVine-KEM-192` | `0x03` | 76 | 228 | 152 | 152 | 60 | 16 | 3 |
| `BiVine-KEM-256` | `0x05` | 102 | 306 | 204 | 202 | 82 | 20 | 5 |

**Table 2.** Sizes in bytes. `expanded_sk_bytes` is the in-RAM key of the bare-metal API (Section 5.2), not a wire format.

| Parameter set | `pk_bytes` | `sk_bytes` | `expanded_sk_bytes` | `masked_sk_bytes` | `ct_bytes` |
|---|---:|---:|---:|---:|---:|
| `BiVine-Toy` | 2,033 | 97 | 2,530 | 3,986 | 900 |
| `BiVine-KEM-128` | 273,137 (266.7 KB) | 97 | 284,050 | 308,018 | 24,336 (23.8 KB) |
| `BiVine-KEM-192` | 877,985 (857.4 KB) | 97 | 901,186 | 950,690 | 51,984 (50.8 KB) |
| `BiVine-KEM-256` | 2,101,641 (2,052.4 KB) | 97 | 2,143,354 | 2,230,922 | 93,636 (91.4 KB) |

The sizes follow these formulas:

```text
pk_bytes          = 1 + 32 + K * o * o
sk_bytes          = 1 + 96
expanded_sk_bytes = 1 + 2 * v * o + 96 + pk_bytes
masked_sk_bytes   = 1 + 6 * v * o + 288 + 8 * v + 24 * o + 64 + pk_bytes
ct_bytes          = n * n
```

### 2.2 Security Estimates

**Table 3.** Decryption failure rate and estimated post-quantum security in bits (`analysis/security_estimator.py`).

| Parameter set | DFR | Double-KKM (conservative) | Standard | Fast rectangular MM | Floor (Krylov limit) |
|---|---:|---:|---:|---:|---:|
| `BiVine-Toy` | $\le 2^{-80.0}$ | 30.7 | 35.1 | — | — |
| `BiVine-KEM-128` | $\le 2^{-208.0}$ | 139.4 | 146.7 | 139.1 | 138.4 |
| `BiVine-KEM-192` | $\le 2^{-272.0}$ | 203.1 | 210.9 | 202.8 | 202.1 |
| `BiVine-KEM-256` | $\le 2^{-336.0}$ | 267.7 | 276.0 | 267.5 | 266.7 |

These estimates are the cost of the best Support Minors attack on the ciphertext:

- **Double-KKM:** Support Minors with the Double-KKM bound and Block-Lanczos ($2M$ sparse matrix-vector products).
- **Fast rectangular MM:** stacked Support Minors with fast rectangular matrix multiplication (ADWXXZ, SODA 2025) and $1M$ block Wiedemann.
- **Floor:** the same attack at the Krylov limit, $(r_E + 1) M^2$ field operations. This is what the attack would cost if the dual exponent of matrix multiplication reached $\alpha \ge 0.578$.

The row-annihilator rank drop, Kipnis–Shamir, the kernel attack, rectangular MinRank and the wedge/Schur attacks on the public key all cost more (Section 4 of the paper). These are the project's own estimates.

### 2.3 Design Rule

The parameter sets are the smallest public keys (searched over $o$, $K$ and $r_E$ with $n = 3o$) that satisfy both conditions at security level $\lambda$:

1. **Decryption failure.** $\mathrm{DFR} \le 2^{-(\lambda + 64)}$. The DFR is the dual-branch bound $\left(\frac{q}{q-1}\right)^2 q^{-2(o - r_E + 1)}$ (paper, Section 3.2). With at most $2^{64}$ random-oracle queries, the decryption-failure term of the classical-ROM $\mathsf{FO}^{\not\perp}$ bound is then below $2^{-\lambda}$.
2. **Attack margin.** The cheapest modeled attack costs at least $\lambda + 10$ bits. For Double-KKM Support Minors and the row-annihilator rank drop, the cost used here is the floor of Table 3. Any other modeled attack also counts if it is cheaper.

The rule does not use the generic QROM bound $4q\sqrt{\mathrm{DFR}}$. At $q = 2^{64}$ queries that term would need $\mathrm{DFR} \le 2^{-388}$ for $\lambda = 128$, which would almost double the public key while protecting against a proof artifact rather than a known attack. The QROM statement in [paper/proofs/qrom_fo_and_s2d.md](paper/proofs/qrom_fo_and_s2d.md) still holds; it only gives a weaker concrete bound at these parameters.

`python3 analysis/security_estimator.py` checks both conditions for each production set and exits with an error if one fails. `python3 analysis/param_search.py` repeats the search, and also prints the smallest keys under a 5- or 15-bit margin and under the ML-KEM-like DFR rule and the QROM rule $4q\sqrt{\mathrm{DFR}} \le 2^{-\lambda}$.

---

## 3. Domain Separation

Every XOF input starts with a **header**:

```text
H(tag) = LE8(len(tag)) || tag || id(1B)
```

`tag` is ASCII, at most 40 bytes long, and starts with `"BiVine3/"`. `id` is the parameter-set id. The listed fields follow the header directly. Because the header starts with its own length, no header is a prefix of another one, so two XOF inputs with different tags or different `id` values never coincide, whatever follows the header. For example, `H("BiVine3/R")` for `id = 0x05` is the 11 bytes `09 42 69 56 69 6E 65 33 2F 52 05`. Version 3.1 keeps the `"BiVine3/"` tags of 3.0 on purpose, although the two are wire-incompatible: 3.0 is a research version with no deployments, and mixing the versions fails rather than succeeding silently: the two samplers expand the same seeds into different matrices, so a v3.0 ciphertext decapsulates to the rejection key under v3.1.

### 3.1 KEM and PKE

**Table 4.** Domain tags used by the KEM and the PKE.

| Tag | XOF | Input | Output |
|---|---|---|---|
| `"BiVine3/PKSEED"` | SHAKE256 | `H(tag) \|\| pk_seed_in(32B)` | 32-byte public seed `pk_seed` |
| `"BiVine3/KEYGEN"` | SHAKE256 | `H(tag) \|\| pk_seed(32B) \|\| sk_seed(64B)` | `s_rej(96B)`, `S_L`, `S_R` |
| `"BiVine3/PUB"` | SHAKE128 | `H(tag) \|\| pk_seed(32B) \|\| LE32(idx)` | Public blocks `L_idx`, `P_idx`, `Q_idx` |
| `"BiVine3/PKHASH"` | SHAKE256 | `H(tag) \|\| pk_bytes` | 32-byte `pk_hash` |
| `"BiVine3/R"` | SHAKE256 | `H(tag) \|\| pk_hash(32B) \|\| m(96B)` | Message vector `r` in $\mathbb{F}_{256}^K$ |
| `"BiVine3/E"` | SHAKE256 | `H(tag) \|\| pk_hash(32B) \|\| r_bytes(K B)` | Noise factors `U`, `V` in $\mathbb{F}_{256}^{n \times r_E}$ |
| `"BiVine3/SS"` | SHAKE256 | `H(tag) \|\| pk_hash(32B) \|\| r_bytes(K B) \|\| C_bytes(n² B)` | 32-byte shared secret `ss` |
| `"BiVine3/REJ"` | SHAKE256 | `H(tag) \|\| pk_hash(32B) \|\| s_rej(96B) \|\| C_bytes(n² B)` | 32-byte implicit rejection key `ss_rej` |

The PKE (Section 6.5) uses HPKE, which has its own key schedule and labels, so it adds no tags here.

### 3.2 Masked and Bare-Metal Implementations

These tags are used only by the side-channel-protected implementations. They do not change the inputs or outputs of the KEM.

**Table 5.** Domain tags used by the masked and bare-metal implementations.

| Tag | XOF | Input | Output |
|---|---|---|---|
| `"BiVine3/MASK-CALL-SEED"` | SHAKE256 | `H(tag) \|\| LE64(call_counter) \|\| fresh_entropy(32B)` | Per-call seed `call_seed` for masked decapsulation (see note 1) |
| `"BiVine3/FAULT-REJ"` | SHAKE256 | `H(tag) \|\| pk_hash(32B) \|\| call_seed(32B) \|\| C_bytes(n² B)` | Output on a detected fault: the scramble value inside `decaps_masked_dfa` and the fallback key of the infallible masked wrappers (same layout) |
| `"BiVine3/BM-SK-DIGEST"` | SHAKE256 | `H(tag) \|\| S_L(v*o B) \|\| S_R(v*o B) \|\| s_rej(96B) \|\| pk_hash(32B)` | Digest in the bare-metal `ValidatedSecretKey` token; checked again by `decaps_baremetal` |
| `"BiVine3/MACA-COMMIT"` | SHAKE256 | `H(tag) \|\| pk_hash(32B) \|\| mac_a_l(4*v B) \|\| mac_a_r(4*v B)` | 32-byte `mac_a_commit` of the masked secret key |
| `"BiVine3/SREJ-COMMIT"` | SHAKE256 | `H(tag) \|\| pk_hash(32B) \|\| s_rej(96B)` | 32-byte `s_rej_commit` of the masked secret key |
| `"BiVine3/MASK3-INIT"` | SHAKE256 | `H(tag) \|\| mask_seed(32B)`, then `\|\| D(1B)` when the share count `D` is not 3 | Initial additive and Boolean shares, and MAC matrices, of a `D`-share masked key |
| `"BiVine3/MASK3-REFRESH"` | SHAKE256 | `H(tag) \|\| refresh_seed(32B)`, then `\|\| D(1B)` when `D` is not 3 | Per-call refresh of the shares and MAC tags |
| `"BiVine3/MASK3-DECAPS"` | SHAKE256 | `H(tag) \|\| call_seed(32B)` | Per-call $\mathrm{GL}_o \times \mathrm{GL}_o$ blinding and the refresh seed used after the call |
| `"BiVine3/CFI-S1-MAC"` to `"BiVine3/CFI-S5-DUAL-CHK"` | SHAKE256 | See note 2 | Masked control-flow sponge |
| `"BiVine3/ISW-MASK"` | SHAKE256 | `H(tag) \|\| seed(32B) \|\| lane(1B)` | Mask streams for the ISW gadgets, one per lane (`lane` is `0x00` or `0x01`); see note 3 |

Notes:

1. `call_counter` counts the masked decapsulations on one key. It is not serialized, so it restarts at 0 when a key is loaded, unless the caller restores it with `advance_call_counter`. That function never lowers the counter.
2. The control-flow sponge absorbs, in order: `S1 || S2 || S3 || s3_progress || S4 || s4_progress || S5`. Here `S1` to `S5` are the five stage tags, absorbed as plain bytes without a header: they are labels inside one sponge whose final state is compared with a recomputed expected state, not separate XOF inputs.
   - `s3_progress` is six `LE64` values: the number of kernel vectors lifted per share, first right, then left. Each is expected to equal `t`.
   - `s4_progress` is four `LE64` values: the number of zero-check lanes for branch 1 pass A, branch 1 pass B, branch 2 pass A and branch 2 pass B. Each is expected to equal $n^2$.

   The final state is compared with the state computed from the expected counts.
3. `seed` is `call_seed` during decapsulation, and the caller's `fresh_entropy` in `MaskedSecretKey::from_bytes`.

---

## 4. Field Sampling

These algorithms are normative. Implementations **MUST** follow them exactly to reproduce the test vectors.

### 4.1 `SampleFp(xof, count)`

Every byte is a uniform field element, so one algorithm serves public and secret values alike (`L_i`, `P_i`, `Q_i`, `S_L`, `S_R`, `r`, `U`, `V` and masks):

```text
return xof.squeeze(count)   // byte j is element j; no rejection, no reduction, no bias
```

Successive calls on one XOF stream continue where the previous call stopped: no squeezed byte is skipped or discarded. The sampler takes the same time for every output, so it is constant time without further care.

> [!NOTE]
> Version 3.0 used rejection sampling (`b < 251`) for public values and a 64-bit reduction modulo 251 for secret values. Both are gone in 3.1.

---

## 5. Wire Formats

### 5.1 Public Key

Length: `pk_bytes = 1 + 32 + K * o * o`.

```text
id (1B) || pk_seed (32B) || R_0 (o*o B) || R_1 (o*o B) || ... || R_{K-1} (o*o B)
```

Each `R_idx` is stored in row-major order, one byte per element.

### 5.2 Secret Key

Length: `sk_bytes = 1 + 96`.

```text
id (1B) || seed (96B)
```

`seed` is the KeyGen seed `pk_seed_in (32B) || sk_seed (64B)` (Section 6.2). When decoding a secret key, implementations **MUST** check the parameters, the length and `id`, and then run `KEM.KeyGen_Derand(params, seed)` to obtain `S_L`, `S_R`, `s_rej`, `pk` and `pk_hash`. Every 96-byte seed is a valid key, and the derived key is consistent by construction, so there is no further check.

Implementations may keep the derived key in memory. The bare-metal API stores it as

```text
id (1B) || S_L (v*o B) || S_R (v*o B) || s_rej (96B) || pk_bytes
```

(`expanded_sk_bytes`). It is produced by `expand_sk_baremetal`, together with a token that `decaps_baremetal` checks on every call. This layout is not a wire format.

### 5.3 Masked Secret Key

This is the masked secret key with fault-detection MACs, in `D` shares: `D = 3` (`MaskedSecretKey`, second order in the value probing model) or `D = 5` (`MaskedSecretKey5`, second order also under transition leakage; see Section 6.4). Length: `masked_sk_bytes` (Section 2) for `D = 3`, and `masked_sk_bytes + (D - 3) * (2*v*o + 96 + 8*o)` in general (`masked_sk_bytes_with_shares`). The share count is not encoded: it follows from the length, and a loader for one share count rejects a key with another.

```text
id (1B)
|| s_l0 .. s_l{D-1} (D * v*o B)
|| s_r0 .. s_r{D-1} (D * v*o B)
|| s_rej0 .. s_rej{D-1} (D * 96B)
|| mac_a_l (4*v B) || mac_a_r (4*v B)
|| mac_t_l0..{D-1} (D*4*o B) || mac_t_r0..{D-1} (D*4*o B)
|| mac_a_commit (32B) || s_rej_commit (32B)
|| pk_bytes
```

When decoding a masked secret key, implementations **MUST** check:

- `rank(mac_a_l) == 4` and `rank(mac_a_r) == 4`;
- the share-MAC: $\sum_{s=0}^{D-1} (A S^{(s)} - T^{(s)}) = 0$;
- `mac_a_commit` and `s_rej_commit`;
- trapdoor consistency against `pk`: $O_L^T M_{\text{idx}} O_R = 0$ (the masked key is the one format that embeds `pk` next to the trapdoor, so it is the one format that needs this check) for all `idx` in `0 .. K-1` (checked in masked `D`-share form via a Freivalds zero-syndrome check in `MaskedSecretKey::from_bytes`: $R$ rounds, 2 probes per round, soundness error $\le (1/256 + 1/256^2)^R$; $R = 17, 25, 33$ at levels 1, 3, 5 gives $< 2^{-135.9}, 2^{-199.8}, 2^{-263.8}$, or exactly in `from_bytes_unmasked_check`).

### 5.4 KEM Ciphertext

Length: `ct_bytes = n * n`.

```text
C (n*n B, row-major)
```

### 5.5 PKE Ciphertext

Length: `n * n + len(plaintext) + 16`.

```text
enc (n*n B) || body (len(plaintext) B) || tag (16B)
```

`enc` is the KEM ciphertext. `body || tag` is the ChaCha20-Poly1305 output, that is, the RFC 9180 `ct`.

---

## 6. Algorithms

### 6.1 `ExpandPublicBlocks(params, pk_seed, idx)`

1. `xof = SHAKE128(H("BiVine3/PUB") || pk_seed || LE32(idx))`.
2. `L_idx = SampleFp(xof, v * v)`, a $v \times v$ matrix.
3. `P_idx = SampleFp(xof, v * o)`, a $v \times o$ matrix.
4. `Q_idx = SampleFp(xof, o * v)`, an $o \times v$ matrix.
5. Return `(L_idx, P_idx, Q_idx)`.

### 6.2 `KEM.KeyGen_Derand(params, seed)`

`seed` is 96 bytes: `pk_seed_in (32B) || sk_seed (64B)`.

1. `pk_seed = SHAKE256(H("BiVine3/PKSEED") || seed[0..32], 32)`.
2. `xof = SHAKE256(H("BiVine3/KEYGEN") || pk_seed || seed[32..96])`.
3. `s_rej = xof.squeeze(96)`.
4. `S_L = SampleFp(xof, v * o)`, then `S_R = SampleFp(xof, v * o)`. Both are $v \times o$ matrices.
5. For `idx = 0 .. K-1`:
   - `(L_idx, P_idx, Q_idx) = ExpandPublicBlocks(params, pk_seed, idx)`;
   - `R_idx = (S_L^T · L_idx + Q_idx) · S_R + S_L^T · P_idx`, an $o \times o$ matrix (in characteristic 2 this is the unique $R$ with $O_L^T M_{\text{idx}} O_R = 0$ for $O_L = \binom{S_L}{I_o}$, $O_R = \binom{S_R}{I_o}$).
6. `pk = (id, pk_seed, R_0, ..., R_{K-1})` and `pk_hash = SHAKE256(H("BiVine3/PKHASH") || pk_bytes, 32)`.
7. Return `pk` and `sk = (S_L, S_R, s_rej, pk, pk_hash)`. The serialized secret key is `id || seed` (Section 5.2).

### 6.3 `KEM.Encaps_Derand(pk, m)`

`m` is a 96-byte (768-bit) encapsulation seed.

1. `pk_hash = SHAKE256(H("BiVine3/PKHASH") || pk_bytes, 32)`.
2. `r = SampleFp(SHAKE256(H("BiVine3/R") || pk_hash || m), K)`.
3. `xof_e = SHAKE256(H("BiVine3/E") || pk_hash || r_bytes)`.
4. `U = SampleFp(xof_e, n * r_E)`, then `V = SampleFp(xof_e, n * r_E)`. Both are $n \times r_E$ matrices.
5. `E = U · V^T`, an $n \times n$ matrix.
6. `C = E + Σ_{idx=0}^{K-1} r[idx] · M_idx`, where $M_{\text{idx}} = \begin{pmatrix} L_{\text{idx}} & P_{\text{idx}} \\ Q_{\text{idx}} & R_{\text{idx}} \end{pmatrix}$.
7. `ss = SHAKE256(H("BiVine3/SS") || pk_hash || r_bytes || C_bytes, 32)`.
8. Return `ct = C` and `ss`.

### 6.4 `KEM.Decaps(sk, C)`

Decapsulation runs in constant time. It always runs both branches, and it uses implicit rejection.

1. `ss_rej = SHAKE256(H("BiVine3/REJ") || pk_hash || s_rej || C_bytes, 32)`.
2. Compute $Y = O_L^T C O_R = (S_L^T C_{\text{top}} + C_{\text{bot}}) \binom{S_R}{I_o}$, an $o \times o$ matrix.
3. **Branch 1 (right kernel).**
   1. Run constant-time Gauss–Jordan elimination with a fixed schedule to get $t = 3$ vectors $w_0, w_1, w_2 \in \ker(Y)$. Set the flag `has_1` (see the note below).
   2. Lift each vector: $x_j = \binom{S_R w_j}{w_j} \in O_R$.
   3. Build the $(3n \times K)$ system $[M_i x_j] \cdot \hat{r}_1 = [C x_j]$. Solve it in constant time. The result is `r_hat_1` and the flag `solve_ok_1`, set when the system has full column rank $K$ and is consistent.
4. **Branch 2 (left kernel).** Run the same procedure on $Y^T$:
   1. Find $z_0, z_1, z_2 \in \ker(Y^T)$ and set the flag `has_2`.
   2. Lift each vector: $y_j = \binom{S_L z_j}{z_j} \in O_L$.
   3. Solve $[y_j^T M_i] \cdot \hat{r}_2 = [y_j^T C]$. The result is `r_hat_2` and the flag `solve_ok_2`.
5. **Re-encryption check, both branches.** For $b \in \lbrace 1, 2 \rbrace$:
   1. Compute $\hat{E}_b = C + \sum_i \hat{r}_b[i] \, M_i$ (that is, $C - \sum_i \hat{r}_b[i] M_i$ in characteristic 2).
   2. Derive `U'_b` and `V'_b` from `H("BiVine3/E") || pk_hash || r_hat_b`, as in encapsulation.
   3. Set `fo_ok_b = ct_eq(U'_b · V'_b^T, E_hat_b)` and `ok_b = has_b & solve_ok_b & fo_ok_b`.
6. **Output.**
   1. `r_sel = ct_select(r_hat_1, r_hat_2, ok_1)`.
   2. `ss_ok = SHAKE256(H("BiVine3/SS") || pk_hash || r_sel || C_bytes, 32)`.
   3. Return `ct_select(ss_ok, ss_rej, ok_1 | ok_2)`.

> [!NOTE]
> The unmasked decapsulation sets `has_b` when the nullity is at least 1. The masked decapsulation requires a nullity of at least $t = 3$. This closes a chosen-ciphertext oracle on the case nullity $= 1$. Both rules accept every valid ciphertext, because $o - r_E \ge 12 \ge 3$ for all production parameter sets.

**One implementation.** `decaps`, `decaps_expanded` and `decaps_baremetal` run the same code, `decaps_core` in [crates/bivine-kem/src/decaps_core.rs](crates/bivine-kem/src/decaps_core.rs). It allocates nothing. The step 3 and 4 systems are stored column-major and solved by a fixed-schedule Gauss–Jordan elimination (`ct_solve_colmajor`): each column picks its first unused nonzero row with a branch-free one-hot mask, rows are labelled instead of swapped, and one masked axpy per column both eliminates and normalizes; the system is accepted when every column found a pivot and every unlabelled row has a zero right-hand side. The three entry points differ only in where the public matrices come from (streamed from `pk_seed` with 4-way SHAKE128 across threads, read from an expanded key, or streamed one at a time on bare metal). The core also hardens step 5 and step 6 against single faults, without changing the output: each branch computes the re-encryption check twice (row-major and column-major, with loop counters), the reject decision is derived independently of the accept decision, two output multiplexers must agree, and on any inconsistency the output is `ss_rej` (the bare-metal API returns `FaultDetected` instead).

**Masked decapsulation** (`decaps_masked_dfa`). The output is identical to `KEM.Decaps`. The following values stay in `D`-share masked form during the whole computation (`D` is the share count of the key, 3 or 5):

- `S_L`, `S_R` and `s_rej`;
- the projections `Pi_r` and `Pi_l`;
- `r_hat`, `U'`, `V'` and `E'` (the rank part of `solve_ok` is public: it is computed from the unmasked blinded system `Pi * A * B0 * B1`, which reveals only `rank(A)`; see below);
- `fo_ok`, `ok_b` and `ss_ok`.

The main techniques are:

- **Refresh and arithmetic.** ISW share refresh with `D (D - 1) / 2` pair masks (for `D = 3` the 3-mask refresh of Barthe et al.), ISW-masked RREF, and ISW-masked $U' V'^T - \hat{E}$; every gadget is `(D - 1)`-SNI.
- **Share count and transitions.** With `D = 3` every gadget is second-order secure when each leakage sample depends on one intermediate value. A sample that depends on the old and new contents of a register or bus (transition leakage) can combine two of the three shares, which the compiler and not the source code decides. With `D = 5`, two such samples cover at most four shares, so the implementation stays second-order secure (`D >= 2t + 1`). `scripts/leakage_sim.py` measures both on the compiled Cortex-M3 code.
- **Shuffling.** The MAC row checks and the loops over the $K$ public matrices run in a fresh random order, which hides the processing order from power and EM measurements. The permutation comes from a bitonic sorting network over random 63-bit keys (constant-time comparisons and masked swaps), and it never acts through a memory index: per-index data (the R blocks, the solver's columns, `r_hat`, the MAC rows) is kept in processing order and moved by replaying the network's recorded swaps, and the index itself only enters SHAKE as input. Masked decapsulation always regenerates the public matrices from `pk_seed` in processing order, also for an `ExpandedMaskedSecretKey`: reading pre-expanded matrices at the permuted index would show the order to an attacker who observes memory addresses.
- **Projection and solve.**
  - The projections `Pi_r` and `Pi_l` are ISW-masked, with consistent dummy blending.
  - Before the projected system is unmasked, it is multiplied on the right by `B0 * B1`, one share at a time. `B0` and `B1` are two independent random invertible $K \times K$ matrices, and they are never multiplied together in memory. The unmasked matrix `Pi * A * B0 * B1` then reveals only `rank(A)`, not the row space of `A`, when `A` is rank-deficient.
  - The system is solved with a `D`-share right-hand side (`ct_solve_masked_rhs_shares`), and the result is unblinded share by share: `r = B0 * (B1 * y)`.
- **Shares and hashing.** In $\mathbb{F}_{256}$ the additive shares of an element are XOR shares of its byte, so the arithmetic and Boolean sharings coincide and no A2B or B2A conversion is needed. The `D`-share Boolean-masked `Keccak-f[1600]` (`MaskedShake256`) takes the share bytes directly (after a refresh), and its output bytes are field-element shares. Bit-slicing for the Boolean gadgets is done one share at a time, followed by a refresh.
- **Inversion.** Pivot inverses and nonzero tests use $a^{254}$ and $a^{255}$, computed by a Rivain–Prouff addition chain: squarings are $\mathbb{F}_2$-linear and are applied share by share, and the five multiplications are ISW multiplications with a refreshed second operand (`isw_inv_and_nz`).
- **Fault countermeasures.** Triple-encoded FO zero checks, the 5-stage masked control-flow sponge (Section 3.2, note 2), an infective `late_mac` check, and two `D`-share `SecMux_32` selectors.

### 6.5 `PKE.Encrypt_Derand(pk, plaintext, aad, m)` and `PKE.Decrypt(sk, pke_ct, aad)`

The PKE is single-shot HPKE (RFC 9180) in base mode with `info = ""`:

| Component | Choice | Identifier |
|---|---|---|
| Mode | `mode_base` | `0x00` |
| KEM | BiVine-KEM | `0xFF00 \| id` (unregistered placeholder, see below) |
| KDF | HKDF-SHA256 | `0x0001` |
| AEAD | ChaCha20-Poly1305 | `0x0003` |

BiVine-KEM is used through the generic KEM interface of RFC 9180, Section 4: `Encap(pk)` is `KEM.Encaps(pk)`, with `shared_secret = ss` (32 bytes) and `enc = C_bytes`; `Decap(enc, sk)` is `KEM.Decaps(sk, C)`. Decapsulation never fails (implicit rejection), so a modified `enc` makes `Open` fail at the AEAD. `Nsecret = 32`, `Nenc = n * n`, `Npk = pk_bytes`, `Nsk = sk_bytes`.

**Encrypt:**

1. `(C, ss) = KEM.Encaps_Derand(pk, m)` and `enc = C_bytes`.
2. `ctx = KeyScheduleS(mode_base, ss, info = "", psk = "", psk_id = "")` with `suite_id = "HPKE" || I2OSP(kem_id, 2) || 0x0001 || 0x0003`.
3. `(body, tag) = ctx.Seal(aad, plaintext)`.
4. Return `enc || body || tag`.

**Decrypt:**

1. `ss = KEM.Decaps(sk, C)`.
2. `ctx = KeyScheduleR(mode_base, ss, "", "", "")`.
3. Return `ctx.Open(aad, body || tag)`, or an error if the tag does not verify. The tag is checked before anything is decrypted.

The crate also exposes the full base-mode API (`crate::hpke`): non-empty `info`, multi-message contexts and `Export`. A caller that runs the KEM itself, for example with the bare-metal API, builds a context from the shared secret with `SenderContext::from_shared_secret` / `RecipientContext::from_shared_secret`.

**KEM identifier.** RFC 9180 creates the KEM identifier registry with the "Specification Required" policy and no private-use range. BiVine-KEM is not registered; `0xFF00 | id` (`0xFF00`, `0xFF01`, `0xFF03`, `0xFF05`) is unassigned in the IANA registry and is used here as a placeholder for research only. It is not interoperable with other HPKE implementations.

Known-answer vectors for the whole construction, laid out like RFC 9180 Appendix A (key schedule, Seal at sequence numbers 0, 1, 2, 4, 255 and 256, and three exports, for all four parameter sets), are in [crates/bivine-kem/kat/bivine_hpke_kat.txt](crates/bivine-kem/kat/bivine_hpke_kat.txt). `cargo run --release --example gen_hpke_kat -- --verify` regenerates them and re-derives the key schedule with HKDF directly; `tests/hpke_kat.rs` checks the Toy and level-1 vectors through the public API.

The key schedule is checked against RFC 9180, Appendix A.2.1; SHA-256, HMAC, HKDF and ChaCha20-Poly1305 against RFC 6234, NIST CAVP, RFC 4231, RFC 5869 and RFC 8439 (`crates/bivine-kem/tests/hpke_rfc_vectors.rs`).

---

## 7. Reference Test Vector

The inputs are `params = BiVine-Toy` (`id = 0x00`, `o = 10`, `n = 30`, `K = 20`, `r_E = 6`), `seed = [0xA5; 96]` and `m = [0x5A; 96]`.

| Value | Definition | SHAKE256 output (32 bytes, hex) |
|---|---|---|
| `pk_hash` | `SHAKE256(H("BiVine3/PKHASH") \|\| pk_bytes, 32)` | `7621d5371f56f5d2b6d7478d901113e7e06f5cf78d63f3a86fbff346f1dc19dc` |
| `ct_hash` | `SHAKE256(ct_bytes, 32)` | `6910bc3ecb48591fabd853021c8f364a396a95bf3fbb397f0f6d86e193328359` |
| `ss` | `SHAKE256(H("BiVine3/SS") \|\| ..., 32)` | `51589264c7a585b3e96a584832f3627babd5aef5170ba0d096b493d6cbe03fb2` |
| `ss_rej` for `C[0] ^= 0x01` | `SHAKE256(H("BiVine3/REJ") \|\| ..., 32)` | `208887b89f08affa70ccbe1581b2a0f712f557025a4d94d26a3ce7d6a4cc9c7f` |

Deterministic test vectors for all four parameter sets are in [crates/bivine-kem/kat/bivine_kem_kat.rsp](crates/bivine-kem/kat/bivine_kem_kat.rsp). Two independent implementations check them bit for bit:

- `cargo run --release --example gen_kat -- --verify`
- `python3 analysis/differential_test.py`
