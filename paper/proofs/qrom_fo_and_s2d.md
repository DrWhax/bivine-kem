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
- **Encryption.** The message is a vector $r \in \mathbb{F}_q^K$. Derive the noise factors $(U, V) = G(h_{\mathsf{pk}}, r)$ with a random oracle $G$, and output the single matrix $C = \sum_{i=0}^{K-1} r_i M_i + U V^T$. In the KEM, $r$ is itself derived from a 256-bit seed $m$, and the shared secret is $H(h_{\mathsf{pk}}, r, C)$.
- **Decryption.** Recover $\hat{r}$ from $Y = O_L^T C O_R$ and from $Y^T$ with constant-time dual-branch Gauss–Jordan elimination. Derive $(U', V') = G(h_{\mathsf{pk}}, \hat{r})$ and accept only if $U'(V')^T = C - \sum_i \hat{r}_i M_i$. This check is equivalent to re-encryption (Lean: `BiVineProof.fo_reencryption_equivalence`).

### 1.2 Injectivity

Fix a public key $(M_0, \dots, M_{K-1})$ whose matrices span a space of dimension $K$. Two different pairs $(r, E) \neq (r', E')$ with $\mathrm{rank}(E), \mathrm{rank}(E') \le r_E$ give the same ciphertext only if
$$\sum_i (r_i - r'_i) M_i = E' - E,$$
and the right side has rank at most $2 r_E$. At most $q^{2 r_E (2n - 2 r_E)}$ of the $q^{n^2}$ matrices of size $n \times n$ have rank at most $2 r_E$. A union bound over the $q^K - 1$ nonzero linear combinations gives
$$\gamma_{\text{inj}} = \Pr_{\mathsf{pk}}\left[\exists (r, E) \neq (r', E') : \sum_i r_i M_i + E = \sum_i r'_i M_i + E'\right] \le q^{K + 2 r_E (2n - 2 r_E) - n^2}.$$

**Table 1.** Injectivity bound.

| Parameter set | $(n, K, r_E)$ | Exponent $K + 2r_E(2n - 2r_E) - n^2$ | $\gamma_{\text{inj}}$ |
|---|---|---:|---:|
| `BiVine-KEM-128` | $(183, 120, 37)$ | $-11{,}761$ | $< 2^{-93{,}750}$ |
| `BiVine-KEM-192` | $(270, 180, 58)$ | $-23{,}536$ | $< 2^{-187{,}600}$ |
| `BiVine-KEM-256` | $(357, 236, 79)$ | $-39{,}365$ | $< 2^{-313{,}700}$ |

### 1.3 Decryption Failure Rate

For an honestly generated $(r, U, V)$, decapsulation fails only if one of these events occurs:

1. $U$ or $V$ does not have full column rank $r_E$. The probability is at most $2 \cdot \frac{q}{q-1} q^{-(n - r_E + 1)}$, which is below $2^{-1170}$ at level 1.
2. Both $O_L^T U$ and $O_R^T V$ fail to have full column rank $r_E$. These events are independent (Lean: `BiVineProof.ProbDFR`), so the probability is at most $\left(\frac{q}{q-1}\right)^2 q^{-2(o - r_E + 1)}$.
3. A $(3v \times K)$ linear system, with $3K$ equations in $K$ unknowns, does not have full rank. The probability is at most $q^{-(2K+1)}$, which is below $2^{-1900}$ at level 1.

Event 2 dominates. Therefore
$$\delta_{\text{DFR}} < 2^{-398.6} \ (\text{level 1, } o - r_E = 24), \qquad 2^{-526.1} \ (\text{level 3, } o - r_E = 32), \qquad 2^{-653.7} \ (\text{level 5, } o - r_E = 40).$$

The gaps are chosen for the theorem in Section 1.4: they make $4q\sqrt{\delta_{\text{DFR}}} \le 2^{-\lambda}$ at $q = 2^{64}$ queries, which needs $\delta_{\text{DFR}} \le 2^{-(2\lambda + 132)}$.

### 1.4 Concrete Theorem

We apply the QROM $\mathsf{FO}^{\not\perp}$ theorem of Jiang–Zhang–Chen–Wang–Ma (CRYPTO 2018) and Bindel–Hamburg–Hövelmanns–Hülsing–Persichetti (TCC 2019). Lean checks the game-hopping structure of this theorem in `BiVineProof.QROMFO`.

**Theorem (concrete QROM IND-CCA2 security of `BiVine-KEM`).** *Let $\mathcal{A}$ be a quantum adversary that makes at most $q_G$ and $q_H$ quantum random-oracle queries and $q_D$ classical decapsulation queries. Let $q = q_G + q_H + q_D$. Then there is a quantum OW-CPA adversary $\mathcal{B}$ with about the same running time such that*
$$\mathrm{Adv}_{\text{IND-CCA2}}^{\text{BiVine-KEM}}(\mathcal{A}) \le 2 q \sqrt{\mathrm{Adv}_{\text{OW-CPA}}^{\text{BiVine}}(\mathcal{B})} + 4 q \sqrt{\delta_{\text{DFR}}} + \gamma_{\text{inj}} + \frac{q_D}{2^{256}}.$$

By `BiVineProof.bivine_kem_cpa_composition`,
$$\mathrm{Adv}_{\text{OW-CPA}}^{\text{BiVine}}(\mathcal{B}) \le \mathrm{Adv}_{\text{Dec-BipSS}}(\mathcal{B}_1) + \mathrm{Adv}_{\text{Dec-MinRank}}(\mathcal{B}_2) + 2^{-256}.$$

**Evaluation at $q = 2^{64}$ queries.**

| Parameter set | $\delta_{\text{DFR}}$ | $4 q \sqrt{\delta_{\text{DFR}}}$ | $\gamma_{\text{inj}}$ |
|---|---:|---:|---:|
| `BiVine-KEM-128` | $2^{-398.6}$ | $2^{-133.3}$ | $< 2^{-93{,}750}$ |
| `BiVine-KEM-192` | $2^{-526.1}$ | $2^{-197.1}$ | $< 2^{-187{,}600}$ |
| `BiVine-KEM-256` | $2^{-653.7}$ | $2^{-260.8}$ | $< 2^{-313{,}700}$ |

At $q = 2^{64}$ queries, the decryption-failure and injectivity terms are below $2^{-\lambda}$ at every level. The bound is then dominated by $2q\sqrt{\mathrm{Adv}_{\text{OW-CPA}}}$. This square-root loss is generic to QROM $\mathsf{FO}$ bounds and does not depend on the parameters.

> [!NOTE]
> Earlier parameter sets used $o - r_E = 8$, 9 and 11, with $\delta_{\text{DFR}} < 2^{-143.5}$, $2^{-159.4}$ and $2^{-191.3}$. For them the term $4q\sqrt{\delta_{\text{DFR}}}$ at $q = 2^{64}$ was about $2^{-5.7}$, $2^{-13.7}$ and $2^{-29.7}$, so the theorem gave no meaningful bound at levels 1 and 3. The same generic bound gives about $2^{-3.5}$ for ML-KEM-512 ($\delta = 2^{-139}$). The current gaps remove this problem at the cost of larger keys.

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
