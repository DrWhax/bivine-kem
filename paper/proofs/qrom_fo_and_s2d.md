# Concrete QROM Bound and a Single-Stage Search-to-Decision Theorem

This document supplements [the paper](../main.md). It contains three results:

1. a concrete IND-CCA2 bound for `BiVine-KEM` in the quantum random oracle model (QROM);
2. a single-stage, transpose-free search-to-decision theorem for the bipartite secret subspace;
3. an exact rank-1 hybrid transition for the un-enlarged distribution ($v = 0$), with its consequences and limits.

---

## 1. Concrete QROM IND-CCA2 Bound for BiVine-KEM

### 1.1 The Inner PKE

Let $\mathsf{PKE}_{\text{BiVine}}$ be the deterministic PKE inside `BiVine-KEM` ([SPEC.md](../../SPEC.md), Section 6):

- **Public key.** $(M_0, \dots, M_{K-1}) \sim \mathcal{Z}_{\text{bip}}(o; n, K)$ over $\mathbb{F}_q$, with $q = 251$, $n = 3o$ and $K \le v = 2o$.
- **Notation.** $h_{\mathsf{pk}}$ is the public key hash `pk_hash`.
- **Encryption.** The message is a vector $r \in \mathbb{F}_q^K$. Derive the noise factors $(U, V) = G(h_{\mathsf{pk}}, r)$ with a random oracle $G$, and output the single matrix $C = \sum_{i=0}^{K-1} r_i M_i + U V^T$. In the KEM, $r = G_0(h_{\mathsf{pk}}, m)$ is derived from a 768-bit (96-byte) seed $m$, the implicit-rejection secret $s_{\text{rej}}$ is 768 bits (96 bytes), and the shared secret is $H(h_{\mathsf{pk}}, r, C)$.
- **Decryption.** Recover $\hat{r}$ from $Y = O_L^T C O_R$ and from $Y^T$ with constant-time dual-branch Gauss–Jordan elimination. Derive $(U', V') = G(h_{\mathsf{pk}}, \hat{r})$ and accept only if $U'(V')^T = C - \sum_i \hat{r}_i M_i$. This check is equivalent to re-encryption (Lean: `BiVineProof.fo_reencryption_equivalence`).

### 1.2 Injectivity

Condition on any fixed secret subspace pair $(O_L, O_R)$. Each public matrix $M_i$ is drawn uniformly and independently from the $(n^2 - o^2)$-dimensional space $\mathcal{V}(O_L, O_R) = \lbrace M \in \mathbb{F}_q^{n \times n} : O_L^T M O_R = 0 \rbrace$ of cardinality $q^{n^2 - o^2}$. Two different pairs $(r, E) \neq (r', E')$ with $\mathrm{rank}(E), \mathrm{rank}(E') \le r_E$ give the same ciphertext only if
$$\sum_{i=0}^{K-1} (r_i - r'_i) M_i = E' - E,$$
and the right side has rank at most $t = 2 r_E$. For any fixed nonzero $\Delta r = r - r' \in \mathbb{F}_q^K \setminus \lbrace 0 \rbrace$, the linear combination $\sum_i \Delta r_i M_i$ is uniform on $\mathcal{V}(O_L, O_R)$. In $\mathbb{F}_q^{n \times n}$, the number of matrices of rank at most $t$ is
$$\sum_{j=0}^{t} \prod_{i=0}^{j-1} \frac{(q^n - q^i)^2}{q^j - q^i} \le 2 \cdot q^{t(2n - t)}$$
for $q = 251$ (the $j = t$ term is bounded by $\prod_{i=1}^{\infty}(1 - q^{-i})^{-1} \cdot q^{t(2n-t)} < 1.005\, q^{t(2n-t)}$, and the lower-rank terms decay geometrically by at least $q^{-2(n-t)}$). Intersecting with $\mathcal{V}(O_L, O_R)$ only shrinks this count, so for each nonzero $\Delta r$ the collision probability is at most $2 \cdot q^{2 r_E (2n - 2 r_E) - (n^2 - o^2)}$. A union bound over the $q^K - 1 < q^K$ nonzero differences $\Delta r$ gives
$$\gamma_{\text{inj}} = \Pr_{\mathsf{pk}}\left[\exists (r, E) \neq (r', E') : \sum_i r_i M_i + E = \sum_i r'_i M_i + E'\right] \le 2 \cdot q^{K + 2 r_E (2n - 2 r_E) - (n^2 - o^2)}.$$

**Table 1.** Injectivity bound.

| Parameter set | $(o, n, K, r_E)$ | Exponent $K + 2r_E(2n - 2r_E) - (n^2 - o^2)$ | $\gamma_{\text{inj}}$ |
|---|---|---:|---:|
| `BiVine-KEM-128` | $(52, 156, 101, 40)$ | $-2{,}971$ | $< 2^{-23{,}600}$ |
| `BiVine-KEM-192` | $(76, 228, 152, 60)$ | $-5{,}736$ | $< 2^{-45{,}700}$ |
| `BiVine-KEM-256` | $(102, 306, 202, 82)$ | $-9{,}558$ | $< 2^{-76{,}100}$ |

### 1.3 Decryption Failure Rate

For an honestly generated $(r, U, V)$, decapsulation fails only if one of these events occurs:

1. $U$ or $V$ does not have full column rank $r_E$. The probability is at most $2 \cdot \frac{q}{q-1} q^{-(n - r_E + 1)}$, which is below $2^{-930}$ at level 1.
2. Both $O_L^T U$ and $O_R^T V$ fail to have full column rank $r_E$. These events are independent (Lean: `BiVineProof.ProbDFR`), so the probability is at most $\left(\frac{q}{q-1}\right)^2 q^{-2(o - r_E + 1)}$.
3. A $(3v \times K)$ linear system, with $3K$ equations in $K$ unknowns, does not have full rank. The probability is at most $q^{-(2K+1)}$, which is below $2^{-1600}$ at level 1.

Event 2 dominates. Therefore
$$\delta_{\text{DFR}} < 2^{-207.2} \ (\text{level 1, } o - r_E = 12), \qquad 2^{-271.0} \ (\text{level 3, } o - r_E = 16), \qquad 2^{-334.8} \ (\text{level 5, } o - r_E = 20).$$

The gaps follow the design rule of [SPEC.md](../../SPEC.md), Section 2.3: $\delta_{\text{DFR}} \le 2^{-(\lambda + 64)}$, so that the decryption-failure term of the classical-ROM bound, about $q \cdot \delta_{\text{DFR}}$ up to a small constant (Hofheinz–Hövelmanns–Kiltz 2017), is at most $2^{-\lambda}$ at $q = 2^{64}$ queries. They are not chosen to make the QROM term $4q\sqrt{\delta_{\text{DFR}}}$ of Section 1.4 small; see the discussion after the evaluation table.

### 1.4 Concrete Theorem

We apply the QROM $\mathsf{FO}^{\not\perp}$ theorem of Jiang–Zhang–Chen–Wang–Ma (CRYPTO 2018) and Bindel–Hamburg–Hövelmanns–Hülsing–Persichetti (TCC 2019), together with one initial O2H hop that replaces the seed-derived challenge message $r = G_0(h_{\mathsf{pk}}, m)$ ($m \stackrel{\$}{\leftarrow} \lbrace 0, 1 \rbrace^{768}$) by a uniform message $r \stackrel{\$}{\leftarrow} \mathbb{F}_{251}^K$, and one O2H hop for the 768-bit implicit-rejection secret $s_{\text{rej}}$. Lean checks the game-hopping structure of the $\mathsf{FO}^{\not\perp}$ reduction in `BiVineProof.QROMFO`.

**Theorem (concrete QROM IND-CCA2 security of `BiVine-KEM`).** *Let $\mathcal{A}$ be a quantum adversary that makes at most $q_{G_0}$, $q_G$, $q_H$ and $q_{\text{REJ}}$ quantum random-oracle queries and $q_D$ classical decapsulation queries. Let $q = q_{G_0} + q_G + q_H + q_{\text{REJ}} + q_D$. Then there is a quantum OW-CPA adversary $\mathcal{B}$ against the uniform-message inner PKE with about the same running time such that*
$$\mathrm{Adv}_{\text{IND-CCA2}}^{\text{BiVine-KEM}}(\mathcal{A}) \le 2 q \sqrt{\mathrm{Adv}_{\text{OW-CPA}}^{\text{BiVine}}(\mathcal{B})} + 4 q \sqrt{\delta_{\text{DFR}}} + \gamma_{\text{inj}} + 4 q \cdot 2^{-384} + \frac{q_D}{2^{256}}.$$

Here $4 q \cdot 2^{-384} = 2 q \sqrt{2^{-768}} + 2 q \sqrt{2^{-768}}$ accounts for both the $G_0$ seed-expansion hop on the 768-bit encapsulation seed $m$ and the QROM O2H hop on the 768-bit implicit-rejection secret $s_{\text{rej}}$. By `BiVineProof.bivine_kem_cpa_composition` (for uniform secrets) and the sampling-bias bound below,
$$\mathrm{Adv}_{\text{OW-CPA}}^{\text{BiVine}}(\mathcal{B}) \le R_\infty \left( \mathrm{Adv}_{\text{Dec-BipSS}}(\mathcal{B}_1) + \mathrm{Adv}_{\text{Dec-MinRank}}(\mathcal{B}_2) + 251^{-K} \right),$$
where $R_\infty \le 1 + 2^{-40.0}$ is the sampling-bias factor (see below) and $251^{-K} < 2^{-805.1}$ at level 1 ($2^{-1{,}211.7}$ at level 3, $2^{-1{,}610.2}$ at level 5) is the uniform-message guessing probability over $\mathbb{F}_{251}^K$ once the challenge ciphertext is replaced by a uniform matrix.

**Sampling bias.** `SampleSecretFp` reduces a 64-bit word mod 251. The output is not exactly uniform. Because $2^{64} \equiv 69 \pmod{251}$, each output value has probability at most $(1 + 182 \cdot 2^{-64})/251$. The scheme samples $N = 2vo + K + 2nr_E$ secret elements per key pair and ciphertext ($S_L$, $S_R$, $r$, $U'$, $V'$): $N = 23{,}397$, $50{,}616$ and $92{,}002$ at levels 1, 3 and 5. The joint max-divergence from uniform is
$$R_\infty \le (1 + 182 \cdot 2^{-64})^N \le 1 + 2^{-41.9},\ 1 + 2^{-40.8},\ 1 + 2^{-40.0}.$$
For any event $E$, $\Pr_{\text{real}}[E] \le R_\infty \cdot \Pr_{\text{uniform}}[E]$. OW-CPA success and decryption failure are such events. Thus the bias multiplies $\mathrm{Adv}_{\text{OW-CPA}}$ and $\delta_{\text{DFR}}$ by at most $1 + 2^{-40.0}$. It adds no term, and the table below does not change. An additive statistical-distance argument is weaker here: it gives $N \cdot 2^{-58.4} \approx 2^{-43.9}$ to $2^{-41.9}$, which is above $2^{-\lambda}$.

**KeyGen seed-salting note.** `KeyGen` takes a 96-byte seed `pk_seed_in (32B) || sk_seed (64B)`, derives `pk_seed = SHAKE256(H("BiVine3/PKSEED") || pk_seed_in, 32)` independently of `sk_seed`, and derives `(s_rej, S_L, S_R)` from `SHAKE256(H("BiVine3/KEYGEN") || pk_seed || sk_seed)`, where `H(tag) = LE8(len(tag)) || tag || id` (SPEC.md, Section 3). The serialized secret key is this seed, so these are also the only secrets a stored key holds. Because `pk_seed` does not depend on `sk_seed`, observing `pk_seed` gives no single-hash Grover shortcut to `sk_seed`; because `pk_seed` salts the 512-bit `sk_seed`, multi-user key-seed search over $U$ keys retains full security beyond NIST Level 5.

**Evaluation at $q = 2^{64}$ queries.**

| Parameter set | $\delta_{\text{DFR}}$ | $4 q \sqrt{\delta_{\text{DFR}}}$ | $q \cdot \delta_{\text{DFR}}$ (classical ROM) | $4 q \cdot 2^{-384}$ ($m, s_{\text{rej}}$ O2H) | $2 q \sqrt{251^{-K}}$ | $\gamma_{\text{inj}}$ |
|---|---:|---:|---:|---:|---:|---:|
| `BiVine-KEM-128` | $2^{-207.2}$ | $2^{-37.6}$ | $2^{-143.2}$ | $2^{-318}$ | $< 2^{-337}$ | $< 2^{-23{,}600}$ |
| `BiVine-KEM-192` | $2^{-271.0}$ | $2^{-69.5}$ | $2^{-207.0}$ | $2^{-318}$ | $< 2^{-540}$ | $< 2^{-45{,}700}$ |
| `BiVine-KEM-256` | $2^{-334.8}$ | $2^{-101.4}$ | $2^{-270.8}$ | $2^{-318}$ | $< 2^{-740}$ | $< 2^{-76{,}100}$ |

At $q = 2^{64}$ queries, the seed-expansion, implicit-rejection, message-guessing and injectivity terms are far below $2^{-\lambda}$ at every level. The QROM decryption-failure term $4q\sqrt{\delta_{\text{DFR}}}$ is not: it is $2^{-37.6}$, $2^{-69.5}$ and $2^{-101.4}$. So, at these parameters, the theorem gives a meaningful bound only for adversaries with fewer quantum queries ($4q\sqrt{\delta_{\text{DFR}}} \le 2^{-\lambda}$ needs $q \le 2^{-\lambda - 2} \delta_{\text{DFR}}^{-1/2}$, that is $q \le 2^{-26.4}$ at level 1, which is no adversary at all).

We accept this, for three reasons:

1. **It is a proof artifact.** The square root comes from the generic O2H step and applies to every scheme with a nonzero DFR. The same bound gives about $2^{-3.5}$ for ML-KEM-512 ($\delta = 2^{-139}$), and ML-KEM is sized with a DFR criterion, not with this term. No attack is known that turns decryption failures into a $\sqrt{\delta}$ advantage; failure-boosting attacks need about $1/\delta$ queries.
2. **The bound is not tight anyway.** It also loses a square root on $\mathrm{Adv}_{\text{OW-CPA}}$, at every DFR.
3. **The cost is large.** Making $4q\sqrt{\delta_{\text{DFR}}} \le 2^{-\lambda}$ at $q = 2^{64}$ needs $\delta_{\text{DFR}} \le 2^{-(2\lambda + 132)}$. Under that rule ($o - r_E = 24$, 32 and 40, margin $+10$) the parameter search `analysis/param_search.py` gives public keys of 504.0 KB, 1,561.9 KB and 3,532.1 KB, against 266.7 KB, 857.4 KB and 2,052.4 KB for the parameter sets.

The parameters are therefore sized with the classical-ROM term $q \cdot \delta_{\text{DFR}} \le 2^{-\lambda}$ (column 4), and the QROM theorem is stated for what it is: a qualitative IND-CCA2 guarantee in the QROM whose concrete value at $q = 2^{64}$ is dominated by a generic loss.

> [!NOTE]
> Earlier still, parameter sets used $o - r_E = 8$, 9 and 11, with $\delta_{\text{DFR}} < 2^{-143.5}$, $2^{-159.4}$ and $2^{-191.3}$. Their classical-ROM term $q \cdot \delta_{\text{DFR}}$ at $q = 2^{64}$ was $2^{-79.5}$, $2^{-95.4}$ and $2^{-127.3}$, below the respective $\lambda$ by much less than the current sets.

---

## 2. Single-Stage Transpose-Free Search-to-Decision

In Note 000067 (`proof-theorem.tex`), the general (non-symmetric) operator $f(X) = \sum_{i=1}^6 A_i X B_i$ is derived from symmetric or alternating UOV $\mathcal{Z}(o; n, K)$ in two stages:

- **Step 1 (`lem:search`).** Search-$\mathcal{Z}(o; n, K)$ implies that $\Phi_\kappa(L_w, \Gamma_w, H) = \sum_{w \in \lbrace 0,1 \rbrace} (A_w \bar{L}_w B + A_w \Gamma_w) + H B$ is pseudorandom, for symmetric or alternating $\bar{L}_w$. The dimension shrinks from $s_1$ to $s_2 \le s_1^{1-3c}$.
- **Step 2 (removing transposes).** Step 1 is applied a second time to hide a transpose inside $Z$. The dimension shrinks again, to $t \le s_2^{1-3c} \approx s^{1-6c}$, and the operator has 6 matrix products.

With a bipartite secret subspace, one stage is sufficient.

### Theorem (transpose-free operator from a bipartite secret subspace)

*Let $\mathcal{Z}_{\text{bip}}(o; n, K)$ be the distribution of $K$ uniformly random general $n \times n$ matrices over $\mathbb{F}_q$ with $O_L^T M_i O_R = 0$, where $O_L, O_R \subset \mathbb{F}_q^n$ are two independent uniform $o$-dimensional subspaces. For inputs $x = (L_0, L_1, \Gamma_0, \Gamma_1, H)$ with $L_w \in \mathbb{F}_q^{s \times s}$, $\Gamma_w \in \mathbb{F}_q^{s \times t}$ and $H \in \mathbb{F}_q^{t \times s}$, none of them required to be symmetric, and a uniform key $\kappa = (A_0, A_1, B)$, define the bipartite operator*
$$\Phi^{\text{bip}}_\kappa(x) = A_0 L_0 B + A_1 L_1 B + A_0 \Gamma_0 + A_1 \Gamma_1 + H B.$$
*Assume Search-$\mathcal{Z}_{\text{bip}}(o; n, K)$, in the form of Note 000067, Theorem 1, against classical or quantum circuits. Then $\mathcal{D}_{\text{bip}}(s, t, k)$ is pseudorandom for all $t \le s^{1-3c}$ and $k \le s^{g(1-c)}/2$. This gives a transpose-free operator with 4 products in a single stage, so Step 2 of Note 000067 is not needed.*

*Proof sketch.*

1. **Lifting without symmetry.** Fix $(O_L, O_R)$. Draw two independent uniform projections $\pi_L, \pi_R \in \mathbb{F}_q^{o \times n}$. With probability greater than $(1/4)^2 = 1/16$, both are invertible on $O_L$ and $O_R$ respectively. This gives unique $U_L, U_R \in \mathbb{F}_q^{n \times o}$ with $\pi_L U_L = I_o$ and $\pi_R U_R = I_o$. Set $J_L = \binom{I}{\pi_L}$ and $J_R = \binom{I}{\pi_R}$. The surjective map $\Lambda \mapsto J_L^T \Lambda J_R$ lifts each general $n \times n$ matrix $M$ to an $(n+o) \times (n+o)$ matrix $\Lambda = \begin{pmatrix} L & P \\ Q & \Lambda_{22} \end{pmatrix}$. Here $L \in \mathbb{F}_q^{n \times n}$ is a general matrix, and
   $$-\Lambda_{22} = U_L^T L U_R + U_L^T P + Q U_R.$$
2. **Shift and enlargement identities.** Let $N_L, N_R \in \mathbb{F}_q^{v \times n}$ be independent and uniform, with $J_{N_L} = \binom{I}{N_L}$ and $J_{N_R} = \binom{I}{N_R}$. Define the shift $\mathcal{S}^{\text{bip}}_{\kappa'}(L_w, \Gamma_w, H) = (L_w, \Gamma_w - L_w B', H - \sum_w A'_w L_w)$. Then
   $$\Phi^{\text{bip}}_{(A_w J_{N_L}^T, J_{N_R} B)}(x) = \Phi^{\text{bip}}_{(A_w, B)}(J_{N_L}^T L_w J_{N_R}, J_{N_L}^T \Gamma_w, H J_{N_R}),$$
   $$\Phi^{\text{bip}}_{\kappa + \kappa'}(\mathcal{S}^{\text{bip}}_{\kappa'} x) = \Phi^{\text{bip}}_\kappa(x) + \sum_w (A'_w \Gamma_w - A'_w L_w B') + H B'.$$
3. **Pairwise independence and recovery bit by bit.** The Cauchy–Schwarz and Hoeffding argument of `lem:search` recovers every entry of $U_L$, with failure probability at most $b q^{n - v}$. Transposing the inputs recovers $U_R$ in the same way.
4. **Four products.** Stack $\Gamma = \binom{\Gamma_0}{\Gamma_1}$. Then $\Phi^{\text{bip}}(X) = A_0 L_0 B + A_1 L_1 B + A \Gamma + H B$. This operator has 4 products on general inputs, and only one shrinking step, $t \le s^{1-3c}$ instead of $s^{1-6c}$. No transpose has to be removed. $\square$

### Remaining Gap for the Un-Enlarged Distribution

The argument above does not prove search-to-decision for the un-enlarged distribution $\mathcal{Z}_{\text{bip}}(o; n, K)$, that is, for $v = 0$. The pairwise-independence variance bound $W^2 \le q^{n-v} W$ requires embedding the $n \times n$ matrices into larger $(n + v) \times (n + v)$ matrices with $v > n$. Only then is $\Pr[\ker(N - N') \neq 0] \le q^{n - v}$ exponentially small.

---

## 3. Rank-1 Hybrid Transition at $v = 0$

This section works directly on $\mathcal{Z}_{\text{bip}}(o; n, K)$, without enlarging the dimension. We prove an exact transition between adjacent hybrids; Lean checks its algebraic core in `BiVineProof.Rank1S2D`. It gives a polynomial-time search-to-decision reduction for hybrids of constant index $d$, and it identifies an $\Omega(q^d)$ barrier for black-box reductions at $d = \Theta(o)$.

### 3.1 The Hybrids $\mathcal{H}_d$

For $d \in \lbrace 0, 1, \dots, o \rbrace$, the distribution $\mathcal{H}_d$ over $(\mathbb{F}_q^{n \times n})^K$ is sampled as follows:

1. Choose a uniform $o$-dimensional subspace $O_L \subset \mathbb{F}_q^n$.
2. Choose an independent uniform $d$-dimensional subspace $O_R^{(d)} \subset \mathbb{F}_q^n$.
3. Choose $K$ matrices $M_0, \dots, M_{K-1}$ uniformly from $\lbrace M \in \mathbb{F}_q^{n \times n} : O_L^T M O_R^{(d)} = 0 \rbrace$.

Then $\mathcal{H}_o = \mathcal{Z}_{\text{bip}}(o; n, K)$, the distribution of real public keys, and $\mathcal{H}_0$ is the uniform distribution on $(\mathbb{F}_q^{n \times n})^K$.

By `BiVineProof.rank1_hybrid_adjacent_gap`, a distinguisher with advantage $\varepsilon$ between $\mathcal{H}_o$ and $\mathcal{H}_0$ has advantage $\varepsilon_d \ge \varepsilon / o$ on at least one adjacent pair $(\mathcal{H}_d, \mathcal{H}_{d-1})$, $1 \le d \le o$.

### 3.2 Theorem (exact rank-1 hybrid transition)

*Fix an instance $\mathbf{M} = (M_0, \dots, M_{K-1}) \sim \mathcal{H}_d$ with hidden subspaces $(O_L, O_R^{(d)})$, and fix a nonzero probe vector $b \in \mathbb{F}_q^n$. Sample $a_0, \dots, a_{K-1} \in \mathbb{F}_q^n$ and $P, Q \in \mathrm{GL}_n(\mathbb{F}_q)$ independently and uniformly. Define the rank-1 perturbed tuple*
$$\mathbf{M}'(b) = \bigl(P (M_0 + a_0 b^T) Q, \; \dots, \; P (M_{K-1} + a_{K-1} b^T) Q\bigr).$$
*Then, with no statistical error:*

1. *If $b^T O_R^{(d)} = 0$, then $\mathbf{M}'(b)$ is distributed exactly as $\mathcal{H}_d$.*
2. *If $b^T O_R^{(d)} \neq 0$, then $\mathbf{M}'(b)$ is distributed exactly as $\mathcal{H}_{d-1}$.*

*Proof.*

- *Case 1 ($b^T O_R^{(d)} = 0$).* By `BiVineProof.rank1_perturbation_preserves_subspace`, $O_L^T (M_i + a_i b^T) O_R^{(d)} = O_L^T M_i O_R^{(d)} = 0$ for all $i$. Adding $a_i b^T$ is a translation inside the linear space $\lbrace M : O_L^T M O_R^{(d)} = 0 \rbrace$, on which $M_i$ is already uniform given $(O_L, O_R^{(d)})$. The conditional distribution therefore does not change. Re-randomizing with $(P, Q)$ gives exactly $\mathcal{H}_d$.
- *Case 2 ($b^T O_R^{(d)} \neq 0$).* The intersection $O_R' := O_R^{(d)} \cap b^\perp$ has dimension exactly $d - 1$. Choose $e_d \in O_R^{(d)}$ with $b^T e_d = 1$, so that $O_R^{(d)} = O_R' \oplus \operatorname{span}(e_d)$. By `BiVineProof.rank1_perturbation_drops_dim_exact`:
  - $O_L^T (M_i + a_i b^T) O_R' = 0$ for all $i$;
  - $O_L^T (M_i + a_i b^T) e_d = O_L^T a_i$.

  Because $\operatorname{rank}(O_L) = o$ and $a_i$ is uniform and independent, $O_L^T a_i$ is uniform on $\mathbb{F}_q^o$ and independent of everything else. In a basis adapted to $O_L$ and $O_R' \oplus \operatorname{span}(e_d)$, every entry of $M_i$ outside the $o \times d$ zero block is already uniform and independent. Adding the other entries of $a_i b^T$ keeps them uniform and independent of $O_L^T a_i$. So $(M_i + a_i b^T)_i$ is uniform on $\lbrace M : O_L^T M O_R' = 0 \rbrace$, and re-randomizing with $(P, Q)$ gives exactly $\mathcal{H}_{d-1}$. $\square$

### 3.3 Consequences

**Polynomial-time search-to-decision at constant $d$.** Let $\mathcal{D}$ distinguish $\mathcal{H}_d$ from $\mathcal{H}_{d-1}$ with advantage $\varepsilon_d$. By the theorem, each probe $b$ gives a membership test for the $(n-d)$-dimensional annihilator $(O_R^{(d)})^\perp$:

- $b \in (O_R^{(d)})^\perp$ gives samples from $\mathcal{H}_d$;
- $b \notin (O_R^{(d)})^\perp$ gives samples from $\mathcal{H}_{d-1}$.

Each test needs $O(\varepsilon_d^{-2} \log n)$ independent trials with fresh $(a_i, P, Q)$. A random probe lies in $(O_R^{(d)})^\perp$ with probability $q^{-d}$. Random probes therefore find a basis $b_1, \dots, b_{n-d}$ of $(O_R^{(d)})^\perp$, and hence the secret subspace $O_R^{(d)} = \ker([b_1, \dots, b_{n-d}]^T)$, with $O(n \cdot q^d \cdot \varepsilon_d^{-2} \log n)$ queries and no dimension enlargement. This is polynomial for $d = 1$ (cost $O(n q \varepsilon_1^{-2} \log n)$) and, more generally, for $d = O(\log_q n)$.

**Barrier at $d = \Theta(o)$.** The method fails when $\mathcal{D}$ only distinguishes $\mathcal{H}_o$ from $\mathcal{H}_{o-1}$:

- A rank-$r$ perturbation $M_i \mapsto M_i + A_i B^T$, with $B \in \mathbb{F}_q^{n \times r}$, preserves $\mathcal{H}_o$ if and only if $\operatorname{col}(B) \subseteq O_R^\perp$. This holds with probability $q^{-ro}$, which is exponentially small in $o$.
- For every other $B$, $\dim(O_R \cap \operatorname{col}(B)^\perp) = \max(0, o - r)$, and the result is distributed exactly as $\mathcal{H}_{\max(0, o-r)}$. Such a probe reveals nothing about the position of $O_R$.

A black-box reduction at $v = 0$ that uses additive perturbations of this kind must therefore hit the codimension-$o$ subspace $O_R^\perp$. This is an $\Omega(q^o)$ barrier. To get past it at $v = 0$, a reduction needs either:

- non-additive operations on the pencil $(M_0, \dots, M_{K-1})$, such as tensor contractions, which our analysis shows to fail below $K = (v+1)^2$; or
- dimension enlargement with $v > n$, as in Section 2.
