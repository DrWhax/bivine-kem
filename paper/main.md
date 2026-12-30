# Unstructured Post-Quantum Public-Key Encryption from Oil-and-Vinegar Secret Subspaces

This paper addresses the open problems of Crypto Note 000067. It gives a post-quantum version of the note's theorem with tighter parameters, an analysis of the secret subspace assumption, a practical unstructured KEM and PKE (`BiVine-KEM` and `BiVine-PKE`), and a machine-checked Lean 4 formalization.

> [!NOTE]
> `BiVine-KEM` is a new scheme. All security estimates in this paper come from the authors' own analysis. No independent cryptanalysis is available yet.

---

## Abstract

Crypto Note 000067 (*Oil and Vinegar Implies Public-Key Encryption*) shows the following result. Suppose it is classically hard to find the secret totally isotropic subspace of a random oil-and-vinegar key $\mathcal{Z}(o; n, K)$. Then classical IND-CPA one-bit public-key encryption exists, with no second assumption. The parameters are very large ($\lambda > 2^{10^{22}}$, public keys of about $\lambda^{18}$ entries), and the proof covers only classical adversaries.

This work studies the open problems of the note. We do not add algebraic structure: no rings, no cyclic or quasi-cyclic blocks, no layered Rainbow maps, and no Gabidulin codes. Our contributions are:

1. **Analysis of the secret subspace assumption.** We compare the symmetric, alternating and bipartite ($O_L^T M_i O_R = 0$) variants. We give two attacks: a Schur-complement attack on single-product bilinear operators, and a bilinear dual attack on noisy tensor codes. We show that the bipartite variant removes $d = 1$ reconciliation and Pfaffian MinRank, and that it squares the dimension of the exterior and Schur–Macaulay contraction systems.
2. **Post-quantum version of Note 000067.** The theorem holds against uniform QPT, $\mathsf{QPT/poly}$ and $\mathsf{QPT/qpoly}$ adversaries. We extend it to perfectly correct multi-bit encryption with an IND-CCA2 Fujisaki–Okamoto transform in the quantum random oracle model (QROM). The public key size drops from $\lambda^{18}$ to $\lambda^{6+\varepsilon}$ entries, and the mosaic threshold drops from $2^{10^{22}}$ to $2^{2.6 \times 10^{13}}$.
3. **`BiVine-KEM` and `BiVine-PKE`.** The KEM works over $\mathbb{F}_{256} = \mathrm{GF}(2^8)$ with a bipartite secret subspace. A ciphertext is one matrix $C = \sum_i r_i M_i + E$, where $E$ has low rank. Decryption recovers $r$ from the right kernel and from the left kernel of $O_L^T C O_R$. Either kernel is sufficient, so the decryption failure rate (DFR) is at most $2^{-208.0}$, $2^{-272.0}$ and $2^{-336.0}$ for NIST levels 1, 3 and 5. Parameters follow one design rule: $\mathrm{DFR} \le 2^{-(\lambda + 64)}$, and the cheapest known attack at least $\lambda + 10$ bits. At level 1, the public key is 266.7 KB, the ciphertext 23.8 KB and the secret key a 97-byte seed. On a 15-core Apple M5 Pro, key generation takes 1.80 ms, encapsulation 0.91 ms and decapsulation 1.90 ms. The Rust implementation has no dependencies. It includes a `no_std` API without allocation, one decapsulation core shared by all unmasked entry points, a masked decapsulation (3 shares, or 5 shares for transition leakage) with fault countermeasures, and `BiVine-PKE` as HPKE (RFC 9180).
4. **Machine-checked proofs.** A Lean 4 formalization proves 109 theorems in 18 modules, with no `sorry` and no custom axioms. A companion crate defines 46 Rust functions in Lean and checks them at compile time: 21 primitives and 14 whole-function refinements, including the constant-time Gauss–Jordan routines and the fault-checked FO decision of the decapsulation core, plus 11 functions over $\mathbb{F}_{2^8}$ for the evaluation of a binary field.
5. **Limitations.** We discuss the limits of oil-and-vinegar assumptions compared with lattices and codes.

---

## 1. The Secret Subspace Assumption

### 1.1 The UOV Trapdoor and the Secret Subspace

In Unbalanced Oil and Vinegar (UOV), the public key is a set of $K = o$ quadratic forms $p_1, \dots, p_o : \mathbb{F}_q^n \to \mathbb{F}_q$. These forms vanish on a random $o$-dimensional subspace $O \subset \mathbb{F}_q^n$, the *oil space*. The ratio $r = n/o$ is greater than 2, typically about 2.5. Knowledge of $O$ gives a signing trapdoor. On each coset $x + O$ the public map is affine, so solving $p(x + o') = y$ for $o' \in O$ needs only $o \times o$ linear algebra.

This trapdoor is many-to-one: each output has about $q^{n-o}$ preimages. It therefore cannot decrypt. Black-box constructions of PKE from generic many-to-one trapdoor functions are ruled out (Bellare–Halevi–Sahai–Vadhan 1998; Impagliazzo–Rudich 1989). Some schemes try to force injectivity by adding equations and hiding a larger oil space, for example OliVier (EFR24). Chosen-ciphertext key recovery breaks them (Cornaggia, ePrint 2025/2266).

Note 000067 does not use the trapdoor. It uses the *secret subspace* distribution $\mathcal{Z}(o; n, K)$, also called planted totally isotropic subspace (PTIS). A sample is a list of $K$ bilinear forms $M_1, \dots, M_K \in \mathbb{F}_q^{n \times n}$ that vanish on $O \times O$. Table 1 lists the related assumptions.

**Table 1.** Assumptions related to oil-and-vinegar keys.

| Assumption | Problem | Known relations |
|---|---|---|
| $\mathsf{OW\text{-}UOV}(n, o)$ | Given $p_1, \dots, p_o$ and $y = p(x)$, find $x'$ with $p(x') = y$. | Implies $\mathsf{Search\text{-}SS}(o; n, o)$ (Note 000067, Corollary 1). The converse is open: direct MQ forgery fixes $v$ variables and solves $o$ equations in $o$ variables without recovering $O$. |
| $\mathsf{Search\text{-}SS}(o; n, K, \sigma)$ | Given $(M_1, \dots, M_K) \sim \mathcal{Z}_\sigma(o; n, K)$, find an $o$-dimensional $O'$ with $(O')^T M_i O' = 0$. | The solution is unique with probability $1 - q^{-\Omega(K o^2)}$ when $K > 4r$. Implies asymptotic post-quantum PKE (Section 2). |
| $\mathsf{Dec\text{-}SS}(o; n, K, \sigma)$ | Distinguish $\mathcal{Z}_\sigma(o; n, K)$ from $K$ uniform forms $\mathcal{U}_\sigma(n, K)$. | The two distributions are statistically far ($\mathrm{TV} = 1 - q^{-\Omega(K o^2)}$) when $K > 2(r-1)$, so the problem is computational. Together with Decisional MinRank, it implies the security of `BiVine-KEM` (Section 3.3). |

### 1.2 Symmetric, Alternating, and Bipartite Forms

Note 000067 does not separate quadratic forms in characteristic 2 from their alternating polar forms. The difference matters for attacks:

- **Odd $q$ (symmetric, $\sigma = +1$).** A quadratic form $p(x) = x^T M x$ corresponds one-to-one to its symmetric polar form $B_p(x, y) = x^T (M + M^T) y$. The condition $x^T M x = 0$ on $O$ gives $d = 1$ reconciliation equations: $K$ quadratic equations in $v = n - o$ variables after fixing $o - 1$ coordinates.
- **Even $q$ (alternating, $\sigma = -1$).** The polar form $B_p(x, y) = p(x+y) - p(x) - p(y)$ is alternating: $B_p(x, x) = 0$, so the diagonal of $M$ disappears. Therefore $d = 1$ reconciliation does not exist, which weakens direct quadratic solving. However, alternating forms lie in $\bigwedge^2 V^\ast$. This exposes them to Ran's exterior wedge attack (`Ran25`, ePrint 2025/1143) and to Pfaffian skew-symmetric MinRank.
- **Bipartite.** Here $M_1, \dots, M_K \in \mathbb{F}_q^{n \times n}$ are general matrices with $O_L^T M_i O_R = 0$ for two independent secret $o$-dimensional subspaces $O_L, O_R \subset \mathbb{F}_q^n$. We write $\mathcal{Z}_{\text{bip}}(o; n, K)$ for this *bipartite secret subspace* distribution. It has three properties:
  1. **No $d = 1$ reconciliation.** In general $x^T M_i x \neq 0$, also for $x \in O_L$ or $x \in O_R$.
  2. **Squared contraction dimension.** In alternating UOV, contracting $\mathbf{u} \in \bigwedge^d V'$ ($\dim V' = v + d$) with $\omega_i \in \bigwedge^2 (V')^\ast$ gives $K \binom{v+d}{d-2}$ linear equations in $\binom{v+d}{d}$ variables. The system linearizes when $K d(d-1) > (v+2)(v+1)$. In $\mathcal{Z}_{\text{bip}}$, a pure tensor $\mathbf{u}_L \otimes \mathbf{u}_R \in \bigwedge^{d_L} V' \otimes \bigwedge^{d_R} W'$ satisfies $\iota_{M_i}(\mathbf{u}_L \otimes \mathbf{u}_R) = 0 \in \bigwedge^{d_L-1} V' \otimes \bigwedge^{d_R-1} W'$. This gives $K \binom{v+d_L}{d_L-1}\binom{v+d_R}{d_R-1}$ equations in $\binom{v+d_L}{d_L}\binom{v+d_R}{d_R}$ variables. The system linearizes only when $K d_L d_R > (v+1)^2$. The Macaulay matrix dimension is therefore squared, $\binom{v+d}{d}^2$ instead of $\binom{v+d}{d}$, and the bit security of this attack doubles. By Pieri's rule, every mixed Schur functor $\mathbb{S}_\lambda(V') \otimes \mathbb{S}_\mu(W')$ (Merz–Ran, `MR26`) has contraction ratio at most $\frac{d_L d_R}{(v+1)^2}$ and dimension at least $\binom{v+d_L}{d_L}\binom{v+d_R}{d_R}$.
  3. **No symmetric or skew-symmetric MinRank.** In a ciphertext $C = \sum_{i=1}^K r_i M_i + E$, the matrices $M_i$ and $E$ are general $n \times n$ matrices. There are no Pfaffians and no symmetry relations to exploit.

Step 0 of Note 000067 (`operator.tex`, Eq. (1)) already uses an off-diagonal block of $S^T L S + S^T P + P^T S$, to separate the left and right secrets $A$ and $B$. Our analysis shows that building this separation into the key distribution makes both the public key and the ciphertext harder to attack.

### 1.3 Attack Regimes

Table 2 lists the best known attack for each parameter regime of $\mathcal{Z}(o; n, K)$, and its effect on `BiVine-KEM` ($r = 3$, $K$ close to $v$).

**Table 2.** Attack regimes.

| Regime | Best known attack | Cost | Effect on `BiVine-KEM` |
|---|---|---|---|
| $r = n/o \le 2$ | Kipnis–Shamir; non-commutative rank (`LQTZ26`) | Polynomial | Excluded ($r = 3$). |
| $2 < r < 3$ | Beullens' intersection attack ($M_1 O \cap M_2 O \neq 0$) | $O(q^{2n - 3o})$ | Does not apply: $\dim = \max(0, 3o - n) = 0$ (Test 1). |
| $r \ge 3$ | Kipnis–Shamir invariant-subspace search | $O(q^{n-2o})$ classical, $O(q^{(n-2o)/2})$ quantum | At least 203 bits quantum. |
| $K > v = n - o$ | Rectangular MinRank on $L(x) = [M_1 x \mid \dots \mid M_K x]$ | Support Minors, rank $v$ | Does not apply: $K \le v$ gives $\mathrm{rank}\,L(x) \le v$. |
| $K \ge v^2/2$ | Linearization at $d = 1$ (symmetric) or $d = 2$ (bipartite, $K \ge v^2$) | Polynomial | Excluded ($K \le v \ll v^2$). |
| $K = O(n)$, $r = 3$ | Exterior or Schur–Macaulay contraction (`Ran25`, `MR26`) | $O(\binom{v+d_L}{d_L}^2 \binom{v+d_R}{d_R}^2)$ (bipartite) | At least 185, 236 and 284 bits for levels 1, 3 and 5. |

"Test $n$" refers to the tests in `analysis/cryptanalysis_suite.py`.

### 1.4 Two New Attacks

#### Theorem A (Schur-complement attack on single-product operators)

Consider a single-product bilinear operator $f(X) = A X B$ with $A \in \mathbb{F}_q^{t \times s}$ and $B \in \mathbb{F}_q^{s \times t}$, and $k$ samples $(X_u, Y_u = A X_u B)$.

1. **Sylvester kernel identity** (Lean: `BiVineProof.single_product_sylvester_kernel`). For any invertible $Y_2$:
   $$A \big(X_1 B - X_2 B Y_2^{-1} Y_1\big) = Y_1 - Y_2 Y_2^{-1} Y_1 = 0 \implies \mathrm{rank}\big(X_1 B - X_2 B Y_2^{-1} Y_1\big) \le s - t.$$
   When $t > s/2$, we have $s - t < t$. Every pair of samples then gives a rank drop.
2. **Determinant-ratio recovery at $s - t = 1$.** Let $a_\perp \in \ker(A) \setminus 0$ and $b_\perp^T \in \ker(B^T) \setminus 0$. Extend $A$ and $B$ to invertible $s \times s$ matrices $\hat{A}$ and $\hat{B}$. The Schur-complement determinant formula applied to $(\hat{A} X_u \hat{B})^{-1}$ gives a constant $c \in \mathbb{F}_q^\times$ such that, for every invertible $X_u$:
   $$b_\perp^T X_u^{-1} a_\perp = c \cdot \frac{\det(Y_u)}{\det(X_u)}.$$
   With $k = s^2 + 1$ samples, Gaussian elimination recovers the rank-1 matrix $b_\perp a_\perp^T$, and therefore $\ker(A)$ and $\ker(B^T)$, in time $O(s^6)$. Test 2 confirms this experimentally. The attack fails when $\rho \ge 2$ (that is, $f(X) = \sum_{i=1}^\rho A_i X B_i$) or when $t \le s/2$.

#### Theorem B (Bilinear dual attack on noisy tensor codes)

Consider any scheme of the Note 000067 form $U = \sum_{k=1}^{K'} Y_k \otimes C_k + E \in \mathbb{F}_q^{\lambda m \times \lambda m}$. The public code matrices $C_1, \dots, C_{K'} \in \mathbb{F}_q^{m \times m}$ are arbitrary (a 0/1 mosaic or uniformly random), and $\mathrm{rank}(E) = r_E$.

Suppose $K' < m$, and let $d_1 = \lfloor m / (K' + 1) \rfloor$. Choose any $d_1$-dimensional subspace $U_{\text{sub}} \subset \mathbb{F}_q^m$. Gaussian elimination gives the common dual subspace
$$V_{\text{sub}} = \lbrace v \in \mathbb{F}_q^m : u^T C_k v = 0 \text{ for all } u \in U_{\text{sub}}, k \in [K'] \rbrace, \qquad d_2 = \dim V_{\text{sub}} \ge m - d_1 K' \ge d_1.$$
Let $\mathcal{W}$ be the $(d_1 \lambda) \times (d_2 \lambda)$ block matrix whose $(p, q)$ block of size $\lambda \times \lambda$ is $\mathcal{W}_{p,q} = \sum_{a,b=1}^m (u_p)_a (v_q)_b U_{a,b}$. The code term $\sum_k Y_k \otimes C_k$ vanishes (Lean: `BiVineProof.bilinear_dual_annihilation`). What remains is $\mathcal{W} = (U_{\text{sub}} \otimes I_\lambda) E (V_{\text{sub}}^T \otimes I_\lambda)$, so $\mathrm{rank}(\mathcal{W}) \le r_E$. For a uniform matrix, $\mathrm{rank}(\mathcal{W}) = d_1 \lambda$. Therefore every secure instance with $K' < m$ must satisfy
$$r_E \ge \left\lfloor \frac{m}{K' + 1} \right\rfloor \lambda.$$
Decryption correctness requires $(\rho_B + \rho_A \rho_B) r_E < \frac{1}{2} t_A t_B$. Together these give the necessary condition
$$K' + 1 > 2 \rho_B (\rho_A + 1) \left(\frac{\lambda}{t_A}\right)\left(\frac{m}{t_B}\right).$$
Test 3 confirms this experimentally.

---

## 2. Post-Quantum Version of Note 000067

### 2.1 Post-Quantum Security Theorem

Note 000067 states Theorem 1 and Corollary 1 for classical circuits only. We checked each step of `proof-theorem.tex` and `proof-mosaic.tex`, and obtain the following result.

**Theorem 1 (post-quantum Note 000067).** *Let $\mathcal{A}$ be one of these adversary classes: (i) uniform QPT; (ii) $\mathsf{QPT/poly}$, quantum circuits of polynomial size with classical advice; (iii) $\mathsf{QPT/qpoly}$, quantum circuits of polynomial size with polynomial quantum advice. Assume the hypothesis of Note 000067, Theorem 1, against $\mathcal{A}$. Then there is a uniform, perfectly correct $L$-bit IND-CPA PKE scheme whose public key and ciphertext are pseudorandom against $\mathcal{A}$. Its Fujisaki–Okamoto transform $\mathsf{FO}^{\not\perp}$ is IND-CCA2 in the QROM.*

*Proof sketch.* The formal components are in `BiVineProof.SecurityComposition`.

1. **Step 1 (`lem:search`) with quantum distinguishers.** Every lifting, shift ($\mathcal{S}_{\kappa'}$) and embedding ($J_N$) in `lem:search` is a classical polynomial-time transformation of the classical samples given to the distinguisher $D$. The pairwise-independence Cauchy–Schwarz argument uses only the acceptance probability $\psi(\omega) = \Pr[D(\omega) = 1] - p \in [-1, 1]$. This is the same for quantum circuits.
2. **Uniform QPT without advice.** In `lem:search`, advice only fixes the hybrid index $i \in [t]$ and the threshold $p_i$. Every hybrid $\mathcal{H}_0, \dots, \mathcal{H}_t$ can be sampled efficiently. A uniform QPT reduction therefore estimates each $p_j$ to accuracy $\eta/2$ with $O(t^2 Q^2 \log t)$ fresh calls to $D$ on $\mathcal{H}_j$. It then selects an $i$ with $|\hat{p}_i - \hat{p}_{i-1}| \ge 4\eta$ and continues without advice.
3. **Quantum advice ($\mathsf{QPT/qpoly}$).** Suppose $D$ uses a quantum advice state $|\psi_n\rangle$ of $a(n) = \mathrm{poly}(n)$ qubits. The reduction calls $D$ $R(n) = 3\ell o n q \lceil (\ell+1)/\eta^2 \rceil = \mathrm{poly}(n)$ times, and reusing one copy of $|\psi_n\rangle$ would disturb it. Because $R(n)$ is polynomial and does not depend on the instance, the reduced circuit takes $|\psi_n\rangle^{\otimes R(n)}$ as advice. This has size $R(n) \cdot a(n) = \mathrm{poly}(n)$ (Lean: `BiVineProof.qpoly_advice_closure`). Each call uses a fresh copy, so the calls stay independent, as Hoeffding's bound requires.
4. **Step 2, the mosaic lemma, and Step 3.** These are classical post-processing hybrids. `BiVineProof.pq_000067_scheme_composition` checks the 4-hybrid composition against an abstract adversary class `G.Adv`.
5. **Perfect multi-bit correctness and QROM IND-CCA2.** Divide the $t(\lambda) t(m) \times t(\lambda) t(m)$ output matrix into $L$ diagonal blocks of size $d_{\text{blk}} = t(\lambda) t(m) / L$. Encrypt $m \in \lbrace 0,1 \rbrace^L$ as $f_B(V) + \mathrm{diag}(m_1 I_{d_{\text{blk}}}, \dots, m_L I_{d_{\text{blk}}})$. Decryption never fails ($\delta_{\text{fail}} = 0$) when $2(6 + 36) \delta \lambda m < d_{\text{blk}}$, because the rank of a submatrix is at most the rank of the matrix. With $\delta_{\text{fail}} = 0$, the standard QROM $\mathsf{FO}^{\not\perp}$ transform (Hofheinz–Hövelmanns–Kiltz 2017; Jiang et al. 2018) gives tight IND-CCA2 security. $\square$

### 2.2 Tighter Exponents and Mosaic Threshold

The proofs in `proof-theorem.tex` and `proof-mosaic.tex` contain three avoidable losses:

1. **Operator sample exponent $\gamma$, from $1/4$ to $1 - \varepsilon$.** In Step 1 of Note 000067, $K \ge n^g \approx s^{g(1-c)}$ is bounded by $2 s^{g/2}$. Step 2 halves it again to $\gamma \le g/4$. The sharper bound $k \le \frac{1}{2} s_2^{g(1-c)} \approx s^{g(1-4c)}$ gives $\gamma = 1 - \varepsilon$ for signature keys ($g = 1$). The grid side $m \approx \lambda^{2/\gamma}$ then drops from $\lambda^8$ to $\lambda^{2+\varepsilon}$, and the public key from $\lambda^{18}$ to $\lambda^{6+\varepsilon}$ entries.
2. **Exact Chernoff bound.** `proof-mosaic.tex` applies Hoeffding's inequality to $u_r \sim \mathrm{Unif}\lbrace 0, \dots, M-1 \rbrace$ with variance proxy $(M-1)^2/4$. The true variance is $(M^2 - 1)/12$. The exact Chernoff rate function $I(\delta) = \sup_{t>0}\big(t\delta - \log \frac{\sinh(Mt/2)}{M\sinh(t/2)}\big)$ improves the decay rate by a factor of 3, which reduces $d \propto I^{-2}$ by a factor of 9.
3. **Joint optimization of $(\rho, M, D, Q)$.** Table 3 shows the result, computed with `analysis/mosaic_tightening.py`.

**Table 3.** Mosaic lemma parameters.

| Construction | $\gamma$ | $M$ | $\rho$ | $d_{\min}$ | Tile threshold $\lambda$ | Public key size |
|---|---:|---:|---:|---:|---:|---:|
| Note 000067 (Hoeffding) | 0.25 | $> 10^4$ | 0.15 | $> 10^{20}$ | $> 2^{10^{22}}$ | $\lambda^{18.0}$ |
| Chernoff, $\gamma = 0.25$ | 0.25 | 6255 | 0.17 | $5.36 \times 10^{17}$ | $> 2^{6.76 \times 10^{18}}$ | $\lambda^{18.0}$ |
| Chernoff, $\gamma = 0.95$ | 0.95 | 286 | 0.16 | $3.19 \times 10^{12}$ | $> 2^{2.60 \times 10^{13}}$ | $\lambda^{6.21}$ |

This reduces the double exponent by almost 9 orders of magnitude. It also shows a limit: every proof based on box windowing and Behrend's construction needs $d = \Omega(M^4)$. Keys of practical size therefore need a different approach than the mosaic lemma. Section 3 gives one.

---

## 3. Construction of BiVine-KEM and BiVine-PKE

### 3.1 Algorithms

We work over the binary field $\mathbb{F}_{256} = \mathbb{F}_2[x]/(x^8+x^4+x^3+x+1)$, the AES field: one byte per element, every byte a valid element, addition by XOR, and multiplication by a constant-time carry-less product (table lookups in registers on NEON, AVX2 and GFNI; masked shifts elsewhere). Version 3.0 used the prime field $\mathbb{F}_{251}$; the switch keeps every parameter set, size and security estimate ([`analysis/f256_evaluation.md`](../analysis/f256_evaluation.md)) and removes rejection sampling, strict decoding and the arithmetic/Boolean masking conversions. The parameters are $(o, n, K, r_E)$ with $n = 3o$, $v = n - o = 2o$, $K \le v$, and $r_E < o$. Every XOF input starts with the header $H(\mathit{tag}) = \mathrm{LE8}(|\mathit{tag}|) \| \mathit{tag} \| \mathit{id}$, which makes the inputs of different calls prefix-free; below, `"X"` stands for $H(\text{"BiVine3/X"})$. [SPEC.md](../SPEC.md) gives the byte-level specification.

**`KeyGen(seed)`**

1. Parse the 96-byte seed as `pk_seed_in (32B) || sk_seed (64B)`. Derive `pk_seed = SHAKE256("PKSEED" || pk_seed_in, 32)` independently of `sk_seed`, and derive the 96-byte (768-bit) rejection secret `s_rej` and the secret matrices $S_L, S_R \in \mathbb{F}_{256}^{v \times o}$ from `SHAKE256("KEYGEN" || pk_seed || sk_seed)`. Decoupling `pk_seed` from `sk_seed` and salting `sk_seed` with `pk_seed` prevents single-hash Grover inversion of `pk_seed` and multi-user key-seed amortization. Every squeezed byte is one uniform field element, so sampling is exact and constant time. The secret $o$-dimensional subspaces are $O_L = \binom{S_L}{I_o}$ and $O_R = \binom{S_R}{I_o} \in \mathbb{F}_{256}^{n \times o}$.
2. For each $i \in \lbrace 0, \dots, K-1 \rbrace$, expand uniform blocks $L_i \in \mathbb{F}_{256}^{v \times v}$, $P_i \in \mathbb{F}_{256}^{v \times o}$ and $Q_i \in \mathbb{F}_{256}^{o \times v}$ from `SHAKE128("PUB" || pk_seed || i)`. This matches the public matrix expansion of FIPS 203 (ML-KEM). Then compute the $o \times o$ corner
   $$R_i = (S_L^T L_i + Q_i) S_R + S_L^T P_i \in \mathbb{F}_{256}^{o \times o}$$
   and set $M_i = \begin{pmatrix} L_i & P_i \\ Q_i & R_i \end{pmatrix} \in \mathbb{F}_{256}^{n \times n}$ (no sign: $-1 = 1$ in characteristic 2). Then $O_L^T M_i O_R = 0$ for all $i$ (Lean: `BiVineProof.Mat.bivine_keygen_orthogonality`).
3. The public key is `id`, `pk_seed` and $R_0, \dots, R_{K-1}$. This seed compression follows Petzoldt. The secret key is stored as `id` and the 96-byte seed, and loading it re-runs `KeyGen` (as in FIPS 203). The in-memory key is $(S_L, S_R)$, `s_rej`, the public key, and its hash `pk_hash`; because it is always derived from the seed, the trapdoor and the public key agree by construction, and no consistency check is needed when a key is loaded. Servers can expand $M_0, \dots, M_{K-1}$ once in memory (`ExpandedPublicKey`, `ExpandedSecretKey`). The expanded and streaming versions give identical outputs.

**`Encaps(pk)`**

1. Sample a 768-bit (96-byte) seed $m$. Expand the message vector $r \in \mathbb{F}_{256}^K$ from `SHAKE256("R" || pk_hash || m)`. At level 1, $8K = 808$ bits, so $r$ retains the full 768 bits of seed entropy.
2. Derive the noise factors $(U, V) \in (\mathbb{F}_{256}^{n \times r_E})^2$ from `SHAKE256("E" || pk_hash || r)`. They have full rank $r_E$ with overwhelming probability.
3. Set $E = U V^T$, so $\mathrm{rank}(E) \le r_E$, and $C = \sum_{i=0}^{K-1} r_i M_i + E \in \mathbb{F}_{256}^{n \times n}$.
4. Output the ciphertext $C$ and the shared secret `ss = SHAKE256("SS" || pk_hash || r || C)[0..32]`. The ciphertext is a single matrix. It needs no separate FO mask, because $E$ is a deterministic function of $r$.

**`Decaps(sk, C)`**

1. Compute the implicit rejection key `ss_rej = SHAKE256("REJ" || pk_hash || s_rej || C)[0..32]`.
2. Compute $Y = O_L^T C O_R \in \mathbb{F}_{256}^{o \times o}$. The public part cancels, so $Y = O_L^T E O_R = (O_L^T U)(V^T O_R)$ (Lean: `BiVineProof.Mat.bivine_projection_cancels_signal`).
3. Run both branches, always:
   - **Branch 1 (right kernel).** Find $w_1, \dots, w_t \in \ker(Y)$, set $x_j = O_R w_j$, and solve $\sum_i \hat{r}_i (M_i x_j) = C x_j$ for $\hat{r}$.
   - **Branch 2 (left kernel).** Find $z_1, \dots, z_t \in \ker(Y^T)$, set $y_j = O_L z_j$, and solve $\sum_i \hat{r}_i (y_j^T M_i) = y_j^T C$ for $\hat{r}$.

   Both branches use constant-time Gauss–Jordan elimination without early exits. One pass over the public matrices builds both linear systems. A second pass computes both sums $\sum_i \hat{r}_i M_i$. The plain, pre-expanded and bare-metal decapsulations run one implementation of these steps (`decaps_core.rs`), which allocates nothing; they differ only in where the public matrices come from.
4. For each branch, compute $\hat{E} = C - \sum_i \hat{r}_i M_i$, derive $(U', V')$ from $\hat{r}$ as in encapsulation, and check in constant time that $U'(V')^T = \hat{E}$. This check is equivalent to full re-encryption (Lean: `BiVineProof.fo_reencryption_equivalence`).
5. If either branch passes the check, return `SHAKE256("SS" || pk_hash || r_hat || C)`. Otherwise return `ss_rej`. The selection uses a constant-time mask, and all intermediate values are erased.

**`BiVine-PKE`** is HPKE (RFC 9180) in base mode over `BiVine-KEM`, with HKDF-SHA256 and ChaCha20-Poly1305: the KEM's shared secret enters the HPKE key schedule, and the KEM ciphertext is `enc`. This is a KEM-DEM composition (Cramer–Shoup) with a standard, separately analyzed DEM instead of a custom one. The `kem_id` is an unregistered placeholder.

### 3.2 Correctness and Decryption Failure Rate

The following bounds hold (Lean: `BiVineProof.bivine_end_to_end_correctness`):

- Branch 1 succeeds if $\mathrm{rank}(O_L^T U) = r_E$ and its $(3v \times K)$ linear system has full rank $K$. The first condition fails with probability $p_{\text{bad}} = 1 - \prod_{j=0}^{r_E - 1}(1 - q^{-(o-j)}) < \frac{q}{q-1} q^{-(o - r_E + 1)}$. The second fails with probability below $q^{-(2K+1)} < 2^{-1900}$.
- Branch 2 succeeds if $\mathrm{rank}(O_R^T V) = r_E$ and its linear system has full rank. This event is independent of the rank of $O_L^T U$, because $U$ and $V$ are independent.
- The dual-branch DFR therefore satisfies
  $$\mathrm{DFR} \le p_{\text{bad}}^2 + 2 q^{-(2K+1)} < \left(\frac{q}{q-1}\right)^2 q^{-2(o - r_E + 1)}.$$

For $q = 256$ this gives:

| Parameter set | $o - r_E$ | DFR | $2^{64} \cdot \mathrm{DFR}$ | ML-KEM DFR at the same level |
|---|---:|---:|---:|---:|
| `BiVine-KEM-128` | 12 | $\le 2^{-208.0}$ | $\le 2^{-144.0}$ | ML-KEM-512: $2^{-139}$ |
| `BiVine-KEM-192` | 16 | $\le 2^{-272.0}$ | $\le 2^{-208.0}$ | ML-KEM-768: $2^{-164}$ |
| `BiVine-KEM-256` | 20 | $\le 2^{-336.0}$ | $\le 2^{-272.0}$ | ML-KEM-1024: $2^{-174}$ |

We choose the gap $o - r_E$ so that $\mathrm{DFR} \le 2^{-(\lambda + 64)}$. In the classical random oracle model, the decryption-failure term of the $\mathsf{FO}^{\not\perp}$ bound is about $q_H \cdot \mathrm{DFR}$, which is then at most $2^{-\lambda}$ for $q_H \le 2^{64}$ queries. The DFR is still far below that of ML-KEM.

We do not size the gap with the generic QROM term $4q\sqrt{\mathrm{DFR}}$. Making that term small at $q = 2^{64}$ needs $\mathrm{DFR} \le 2^{-(2\lambda + 132)}$, about $2^{-388}$ at level 1. That doubles the gap and almost doubles the public key (the smallest level-1 key under that rule is 504.0 KB, against 266.7 KB; [param_search.py](../analysis/param_search.py)), to protect against a loss in the proof rather than against a known attack. The same bound also loses a square root on the OW-CPA advantage, so it is not tight at any DFR. The QROM statement of Section 3.3 still holds at the new parameters, with a weaker concrete bound. Test 5 checks the DFR formula experimentally for $q = 3$ and $q = 5$.

### 3.3 Security

- **IND-CPA and ciphertext pseudorandomness** (Lean: `BiVineProof.bivine_kem_cpa_composition`). A 2-step hybrid gives, for every classical or quantum adversary $D$:
  $$\mathrm{Adv}_{\text{IND-CPA}}^{\text{BiVine}}(D) \le \mathrm{Adv}_{\text{Dec-BipSS}}(D_1) + \mathrm{Adv}_{\text{Dec-MinRank}}(D_2).$$
  For $Q$ challenge ciphertexts the bound is $\mathrm{Adv}_{\text{Dec-BipSS}} + Q \cdot \mathrm{Adv}_{\text{Dec-MinRank}}$ (Lean: `BiVineProof.bivine_kem_multi_challenge_composition`).

  **What the assumptions are.** `Dec-BipSS` says that $K \approx 2o$ random $n \times n$ matrices with a planted pair of $o$-dimensional subspaces satisfying $O_L^T M_i O_R = 0$, at $n = 3o$, are indistinguishable from uniform. It is a *new* assumption. It is related to the UOV assumption, but it is not the UOV assumption: UOV is a search problem about $o$ symmetric quadratic forms sharing one isotropic subspace, while `Dec-BipSS` is a decision problem about $K \approx 2o$ unrestricted bilinear forms with two different subspaces. More than two decades of UOV cryptanalysis therefore do not transfer to it automatically. The attacks in Section 4 are the ones we know how to adapt, and no search-to-decision reduction is known at $r = 3$ (Section 4.5). `Dec-MinRank` is a decisional MinRank problem with the specific noise distribution $E = UV^T$; MinRank itself is well studied, but this distribution and its multi-ciphertext use have only been analyzed here.
- **IND-CCA2 in the QROM.** The underlying PKE is uniquely decodable. Conditioned on $(O_L, O_R)$, each $M_i$ is uniform on the $(n^2 - o^2)$-dimensional space $\lbrace M : O_L^T M O_R = 0 \rbrace$, so the map $(r, E) \mapsto \sum_i r_i M_i + E$ is injective except with probability at most $2 \cdot q^{K + 2 r_E (2n - 2 r_E) - (n^2 - o^2)}$, which is below $2^{-23{,}700}$ at level 1. The DFR is given in Section 3.2. The $\mathsf{FO}^{\not\perp}$ transform with implicit rejection therefore gives IND-CCA2 security in the QROM (Hofheinz–Hövelmanns–Kiltz 2017; Jiang et al. 2018). [proofs/qrom_fo_and_s2d.md](proofs/qrom_fo_and_s2d.md) gives the concrete bound. With 768-bit encapsulation and rejection seeds ($m, s_{\text{rej}}$), the seed and rejection O2H terms ($4q \cdot 2^{-384} = 2^{-318}$) are below $2^{-\lambda}$ at $q = 2^{64}$ queries. The decryption-failure term $4q\sqrt{\delta_{\text{DFR}}}$ is $2^{-38.0}$, $2^{-70.0}$ and $2^{-102.0}$ at $q = 2^{64}$; Section 3.2 explains why we size the parameters with the classical-ROM term $q \cdot \delta_{\text{DFR}} \le 2^{-\lambda}$ instead. The bound also loses a square root on the OW-CPA advantage, as all generic QROM $\mathsf{FO}$ bounds do.
- **`BiVine-PKE`** (Lean: `BiVineProof.bivine_pke_end_to_end_security`). One bound combines KEM pseudorandomness and DEM security. The DEM is the HPKE key schedule with ChaCha20-Poly1305, whose security is analyzed in the HPKE literature (Alwen et al., EUROCRYPT 2021).

---

## 4. Parameters and Cryptanalysis

### 4.1 Security Estimates

`analysis/security_estimator.py` computes all estimates in this section. For Support Minors (Bardet et al., ASIACRYPT 2020; Bardet–Gilard 2025) it searches all column projections $n' \in [r_E + b, n]$, degrees $b \in \lbrace 1, \dots, 5 \rbrace$, and hybrid guesses $a \ge 0$. Quantum attackers get a Grover speedup of $q^{a/2}$ on the guesses. We report a conservative Wiedemann cost $3(r_E+1) M_b^2$, which ignores $K_{\text{eff}}$ in the row weight, and the standard cost $3(r_E+1) K_{\text{eff}} M_b^2$. The estimator also costs Support Minors after the row-annihilator rank drop (Section 4.4, item 6), which removes one rank from the instance. With the smaller gap $o - r_E$ of the v3 sets the drop no longer helps: at level 1 it costs 1.3 bits more than the plain instance, and at levels 3 and 5 the projected instance is too small for Double-KKM. Plain Double-KKM Support Minors is the cheapest attack at all three levels, and the Support Minors columns of Table 4 report it.

**Table 4.** Security estimates in bits. "C/Q" means classical/quantum.

| Parameter set | Level | $(o, n, K, r_E)$ | DFR | Key: KS (C/Q) | Key: Wedge/Schur | CT: Kernel (C/Q) | CT: Support Minors (fast MM / Double-KKM / standard) | Floor ($\alpha \ge 0.578$) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `BiVine-KEM-128` | 1 | $(52, 156, 101, 40)$ | $\le 2^{-208.0}$ | 436 / 228 | 198.9 | 339 / 179 | 139.1 / 139.4 / 146.7 ($b = 3$) | 138.4 |
| `BiVine-KEM-192` | 3 | $(76, 228, 152, 60)$ | $\le 2^{-272.0}$ | 630 / 326 | 251.6 | 500 / 260 | 202.8 / 203.1 / 210.9 ($b = 4$) | 202.1 |
| `BiVine-KEM-256` | 5 | $(102, 306, 202, 82)$ | $\le 2^{-336.0}$ | 839 / 431 | 304.2 | 677 / 349 | 267.5 / 267.7 / 276.0 ($b = 5$) | 266.7 |
| *AltOV-KEM-128* (comparison) | 1 | $(96, 288, 96, 76)$, $\mathbb{F}_{256}$ | $< 2^{-168}$ | 791 / 407 | 201.3 | 626 / 322 | 172.7 / 179.3 (without Pfaffians) | — |

Notes on Table 4:

- **KS:** Kipnis–Shamir key recovery.
- **Kernel:** the combinatorial kernel attack on the ciphertext.
- **Fast MM:** Support Minors with fast rectangular matrix multiplication (ADWXXZ, SODA 2025).
- **Double-KKM:** Support Minors with the conservative Double-KKM cost.
- **Row-annihilator drop:** 140.7 bits at level 1 (Double-KKM, $b = 5$); not applicable with Double-KKM at levels 3 and 5 (quantum hybrid Support Minors: 380.2 and 516.7 bits).
- **Floor:** the cost at the Krylov limit $1 \cdot (r_E + 1) M^2$, which a dual matrix-multiplication exponent $\alpha \ge 0.578$ would reach (Section 4.4).
- **AltOV-KEM-128:** an alternating variant over $\mathbb{F}_{256}$, for comparison. Its public key is 427.5 KB and its ciphertext 40.4 KB (one byte per element). Its row does not include the row-annihilator drop, which lowers its Double-KKM cost by 3.3 bits.

**Design rule.** The parameter sets are the smallest public keys, over $o$, $K \le v$ and $r_E$ with $n = 3o$, that satisfy two conditions at level $\lambda$: $\mathrm{DFR} \le 2^{-(\lambda + 64)}$ (Section 3.2), and a floor of at least $\lambda + 10$ bits, where the floor is the Krylov-limit cost of Double-KKM Support Minors or of the row-annihilator drop, or any other modeled attack if that is cheaper. The margins are $+10.4$, $+10.1$ and $+10.7$ bits. The 10-bit margin is a judgment call: it covers a few further improvements of the size seen in recent years (Section 7, item 2), not an unknown structural attack. `analysis/security_estimator.py` checks the rule and fails if a set violates it.

For comparison, the same search ([param_search.py](../analysis/param_search.py)) with a 5-bit margin gives 241.7, 813.0 and 1,943.4 KB, and with an ML-KEM-like DFR ($o - r_E = 8$ to 10) and a 5-bit margin it gives 186.0, 637.0 and 1,423.9 KB at levels 1, 3 and 5.

The following attacks give no improvement on the three parameter sets:

- Beullens' intersection attack does not apply at $r = 3$.
- Rectangular MinRank on $L(x)$ does not apply, because $K \le v$.
- The bilinear dual attack (Theorem B) is blocked, because $(r_E + 1) K \gg n$.
- The Support Minors Macaulay rank equals that of uniform random MinRank at $b = 1, 2, 3$ (Tests 4 and 6; `analysis/advanced_cryptanalysis.py`, ADV-1).
- The exterior contraction dimension squares as predicted by Pieri's rule ($15 \to 225$, ADV-2).
- Spans of multiple ciphertexts show no correlation (ADV-3).
- With NIST `MAXDEPTH` $= 2^{64}$, the quantum gate counts for the kernel attack and for Kipnis–Shamir are far above the targets (ADV-4: $2^{290.9}$ and $2^{386.5}$ gates at level 1, against a Support Minors cost of $2^{141.5}$ in the same script).

[proofs/qrom_fo_and_s2d.md](proofs/qrom_fo_and_s2d.md) contains the concrete QROM bound, a search-to-decision theorem for the bipartite secret subspace, and the rank-1 hybrid transition theorem with its codimension-$d$ barrier.

### 4.2 Field Size: F16 versus F251

A smaller field such as $\mathbb{F}_{16}$ (4 bits per element) could, in principle, give smaller keys. `analysis/f16_vs_f251_eval.py` shows that it does not. The kernel attack ($q^{r_E/2}$) and the dual-branch DFR ($q^{-2(o - r_E + 1)}$) force $o, n, r_E \propto 1/\log_2 q$. The public key size $K o^2 \log_2 q$ therefore scales as $1/(\log_2 q)^2$, and the ciphertext size $n^2 \log_2 q$ as $1/\log_2 q$. Table 5 compares $\mathbb{F}_{251}$ with the best bit-packed $\mathbb{F}_{16}$ parameters.

**Table 5.** $\mathbb{F}_{251}$ compared with the best $\mathbb{F}_{16}$ parameters.

| Level | Target | $\mathbb{F}_{251}$ (key / CT) | Best $\mathbb{F}_{16}$ (key / CT) | $\mathbb{F}_{251}$ advantage |
|---|---|---|---|---|
| 1 | $\ge 141.4$ bits PQ, DFR $\le 2^{-192}$ | 266.7 KB / 23.8 KB | 314.2 KB / 32.5 KB ($o = 86$, $K = 87$, $r_E = 62$) | Key 15.1% smaller, CT 26.9% smaller, 2.4× fewer field operations |
| 3 | $\ge 207.3$ bits PQ, DFR $\le 2^{-256}$ | 857.4 KB / 50.8 KB | 1,007.8 KB / 69.8 KB ($o = 126$, $K = 130$, $r_E = 94$) | Key 14.9% smaller, CT 27.2% smaller, 2.4× fewer field operations |
| 5 | $\ge 273.4$ bits PQ, DFR $\le 2^{-320}$ | 2,052.4 KB / 91.4 KB | 2,342.5 KB / 127.0 KB ($o = 170$, $K = 166$, $r_E = 130$) | Key 12.4% smaller, CT 28.0% smaller, 2.3× fewer field operations |

The DFR targets are those of the design rule, $2^{-(\lambda + 64)}$. The security targets are the estimates of the $\mathbb{F}_{251}$ sets under the cost model of this script (quantum hybrid Support Minors, with and without the row-annihilator drop). This comparison was made for v3.0 over $\mathbb{F}_{251}$ and carries over unchanged to $\mathbb{F}_{256}$, which v3.1 uses: [`analysis/f256_evaluation.md`](../analysis/f256_evaluation.md) shows that the floor is the same at the same parameters, so the sizes do not change; the case for the switch rests on speed and simpler masking.

### 4.3 End-to-End Attack Experiments

We implemented the main attacks to check that no unexpected drop in cost appears as parameters grow, and to find where the scheme breaks if a design rule is weakened. The small cases use Python (`analysis/challenge_breaker.py`). The larger cases use a multi-threaded Rust attack suite with NEON (`crates/bivine-kem/examples/high_bit_attacks.rs`). The largest instance broken has 30.7 bits of security.

1. **Support Minors, $b = 1$, on `BiVine-Toy` (30.7 bits).** We solved systems of size 1008 × 910 ($o = 6$, $r_E = 4$, 199 ms) and 5040 × 4284 ($o = 8$, $r_E = 5$, 3.20 s). We also solved the real `Params::TOY` instance ($o = 10$, $n = 30$, $K = 20$, $r_E = 6$; a 9900 × 9702 matrix) in 12.31 s. This recovers the 256-bit shared secret from the public key and ciphertext alone. The rank equals that of the uniform case (9701 in both, nullity 1), so the secret subspace causes no rank drop.
2. **Support Minors, $b = 2$, at $r_E / o \in [0.60, 0.67]$** (the parameter sets have 0.77 to 0.80). On instances where $b = 1$ is underdetermined, we solved 825 × 660 ($o = 5$, $r_E = 3$, 88 ms), 4914 × 3185 ($o = 6$, $r_E = 4$, 0.61 s) and 11424 × 8568 ($o = 8$, $r_E = 5$, 5.10 s). Each run recovers $(r, E)$ exactly. Again the rank equals the uniform case.
3. **Combinatorial kernel attack (up to 24 bits).** Over $\mathbb{F}_{256}$ the attack breaks $r_E = 1$ (216 trials of an expected 256), $r_E = 2$ (16 bits, 18,387 trials of an expected 65,536) and $r_E = 3$ (24 bits, 18.3 million trials of an expected $256^3 = 16.8$ million). This confirms the cost $q^{r_E}$. (The trial counts vary between runs with thread scheduling.)
4. **Kipnis–Shamir key recovery.** For balanced bipartite keys ($r = 2$), the attack recovers both 52-dimensional secret subspaces at the level-1 oil dimension ($o = 52$, $n = 104$) in about 26 ms. Over $\mathbb{F}_{256}$ the equal-degree splitting of the characteristic polynomial uses the trace map $\sum_{i < 8d} a^{2^i}$ instead of $a^{(q^d - 1)/2} - 1$. For $n = 2o + d$ with $K = v + 1$, a hybrid eigenvector search with a left-nullspace test breaks $d = 1$ (303 trials of an expected 256) and $d = 2$ (33,290 trials of an expected $256^2$). This confirms the cost $q^{n - 2o}$. With $K \le v$ (all three levels) a simple rank test on $L(x) = [M_0 x \mid \dots \mid M_{K-1} x]$ cannot recognize secret eigenvectors. At $K = v$ (level 3), every eigenvector $x$ of a pencil $(\sum a_i M_i)^{-1}(\sum b_i M_i)$ causes a linear dependency among $M_0 x, \dots, M_{K-1} x$, which gives $\mathrm{rank}\,L(x) \le v - 1$ for secret and non-secret eigenvectors alike. At $K < v$ (levels 1 and 5), $\mathrm{rank}\,L(x) \le K < v$ holds for every $x$.
5. **Estimator extensions.** We extended `analysis/security_estimator.py` to search all $a \in [0, K-1]$. We also added a subspace-projection hybrid of Support Minors ($\delta \ge 0$) and a two-vector rectangular MinRank $[L(x_1) \mid L(x_2)]$. The latter costs 614.2, 857.9 and 1175.7 bits PQ. The best attacks remain at $\delta = 0$ and $a = 0$, with 141.5, 207.3 and 273.5 bits PQ under the cost model of this experiment. Table 4 gives lower estimates, because it uses the Double-KKM cost.

### 4.4 Further Attack Avenues

`analysis/novel_attacks_1_to_4.py`, `crates/bivine-kem/examples/novel_attack_avenue5.rs` and the `analysis/redteam_*.py` scripts test the following attacks.

1. **Decision distinguishers.** We tested four invariants:
   - spectral irreducibility of $\chi_{M_0^{-1} M_1}$;
   - the singularity spectrum of the pencil over $q = 7$;
   - $\mathrm{GL}_n \times \mathrm{GL}_n$ trace moments;
   - the dimension of the associative algebra $\mathbb{F}_q[W_1, \dots, W_{K-1}]$.

   All four distinguish $r = 2$ from uniform with advantage 1: parabolic structure 27/36 and 48/64, singularity bias $z = +15.75$, irreducibility $z = -6.89$. At $r = 3$ the keys are statistically indistinguishable from uniform, and they generate the full matrix algebra $M_n$ (81/81, 144/144).
2. **Bipartite Schur functors and hybrid wedge attacks.** A Weyl hook-length and Pieri scan over all partitions, with hybrid specializations $g \in [0, 15]$, shows that pure exterior powers at $g = 0$ are optimal: 198.9, 251.6 and 304.2 bits (Table 4). A $(d_L, d_R) = (1, 2)$ bipartite wedge solver reaches the predicted threshold $K = \lceil (v+1)^2 / 2 \rceil = 13$ (rank 74/75) and recovers the secret Plücker tensor.
3. **Multi-ciphertext compound-matrix attack** (Lean: `multi_ct_compound_rank1_annihilation`; [nonlinear_srsp_analysis.py](../analysis/nonlinear_srsp_analysis.py)). For every ciphertext $C_t$, $\bigwedge^{r_E+1}(O_L^T C_t O_R) = 0$. From $T$ ciphertexts, without the public key, linear algebra recovers the secret subspaces $(O_L, O_R)$ at $r_E = 1$. This needs $T = 110$ ciphertexts directly, or $T = 12$ with compound-wedge contraction at $d = o = 3$ (rank 399/400). For `BiVine-KEM-128`, $T_{\text{info}} = \lceil 2ov / (o - r_E)^2 \rceil = 76$ ciphertexts determine $(O_L, O_R)$ uniquely (91 and 105 at levels 3 and 5). However, every algorithm we tested fails at real parameters:
   - Compound-wedge linearization at contraction degree $d \in [r_E + 1, o]$ has $\binom{v+d}{d}^2$ unknowns and $\binom{n}{d - r_E - 1}^2$ equations per ciphertext. At level 1 it needs $T \ge 2^{170.0}$ ciphertexts (at $d = 52$, solve cost $\ge 2^{557.5}$ operations) and at least $2^{483.3}$ operations (at $d = 41$, requiring $T \ge 2^{241.6}$ ciphertexts). It needs $2^{257.3}$ and $2^{354.6}$ ciphertexts at levels 3 and 5.
   - Gröbner basis or XL with per-ciphertext kernel witnesses $W_t \in \mathbb{F}_{256}^{o \times (o - r_E)}$ lowers the degree from $2(r_E + 1)$ to 2 or 3. At $T = T_{\text{info}}$ this gives 47,296 cubic or 142,144 quadratic variables at level 1 (and 110,464 / 213,816 cubic variables at levels 3 and 5). The ratio of equations to variables stays below $o / r_E$ for all $T$ (1.30, 1.27 and 1.24), so $d_{\text{reg}} = \Theta(n)$ and the cost exceeds $2^{1000}$ operations.
   - Local search fails because of a flat landscape. We show that $\mathrm{rank}(U^T C_t O_R) = \min(o, r_E + o - d)$, where $d = \dim(U \cap O_L)$, and confirm it for $d = 0, \dots, 10$ on `BiVine-Toy`. At level 1, the rank objective is constant (52) outside a region of density $2^{-30{,}395.5}$ ($d \ge 41$).
4. **Non-commutative rank and hybrid IQS.** The blow-up $\sum_i M_i \otimes X_i$ for $d = 1, 2, 3$ shows a non-commutative rank deficiency at $r = 1.75$ (6/7, 12/14, 18/21) and full non-commutative rank at $r = 3$. A hybrid of random restriction and IQS on a reduced subspace costs 1239.6, 1813.5 and 2435.3 bits quantum.
5. **Plücker-augmented Support Minors, bilateral Cauchy–Binet, and partial key leakage.**
   - Bi-degree $(1, 2)$ Support Minors has fewer columns only when $\binom{n'}{r_E} \le K$, because the Plücker relations are already spanned once the system is solvable. It is 48.2, 79.4 and 112.0 bits worse in column count at levels 1, 3 and 5.
   - Bilateral Cauchy–Binet has degree $r_E$, which gives $2^{117.6}$, $2^{178.2}$ and $2^{242.0}$ monomials at levels 1, 3 and 5 (over $2^{235}$ operations to solve at level 1).
   - Partial key leakage is fatal. One leaked vector $u \in O_L$ gives $K$ linear equations $u^T M_i x = 0$ in $n = 3o$ unknowns. Their kernel has dimension $n - K$ and contains $O_R$. At level 3 ($n - K = o$) the kernel is $O_R$. At levels 1 and 5 it has dimension $o + 3$ and $o + 2$, so $O_R$ is a subspace of codimension 3 or 2 inside it. $O_L$ then follows in the same way. A constant-time implementation with complete erasure of secrets is therefore essential.
6. **Row-annihilator rank drop and multi-contraction inclusion** ([frontier_1_and_2.py](../analysis/frontier_1_and_2.py)).
   - *Row-annihilator rank drop ($K < n$).* For a public vector $a \in \mathbb{F}_q^n$, the space $B_a = \lbrace b : a^T M_i b = 0 \text{ for all } i \rbrace$ has dimension $n_B = n - K$ ($o + 3$, $o$ and $o + 2$ at levels 1, 3 and 5). The row $a^T C B_a = a^T E B_a$ is then known without any secret, and removing it lowers the rank from $r_E$ to $r_E - 1$ on $n_B - 1$ columns. On `BiVine-Toy` this lowers $r_E$ from 6 to 5 and shrinks the Support Minors columns from 9,702 to 2,394, a gain of 0.1 bits. With the gaps $o - r_E = 12$, 16 and 20 of the parameter sets, the column limit $n' \le n_B - 1$ binds: at level 1 the dropped instance costs 140.7 bits under the Double-KKM cost of Table 4, 1.3 bits more than the plain instance (139.4 bits), and at levels 3 and 5 it is too small for Double-KKM. The estimator still costs the drop (`row_annihilator_cost` in `analysis/security_estimator.py`), and the parameter search takes the minimum of both.
   - *Multi-contraction inclusion.* Degree-$s$ contractions $\Phi_s$ in $(M_0, \dots, M_{K-1})$ factor through $\Phi_1$, so $\ker \Phi_1 \subseteq \ker \Phi_s$, and they add no new linear equations ($\mathrm{rank}(\Phi_1 U \Phi_2) = 72 = \mathrm{rank}(\Phi_1)$).
7. **Red-team campaign** (`analysis/goal_shave_7bits_audit.py`, `goal_shave_10bits_audit.py`, `redteam_frontier_attacks_1_to_5.py`, `redteam_section_a_attacks.py`). The campaign covered about 90 attack ideas.
   - *Stacked Support Minors with rectangular matrix multiplication.* Stack all $(n' - r_E)$ blocks $W_{\text{col}}$, $\text{col} \notin S$, into one $((n' - r_E) n) \times (K+1)$ matrix. Then $\kappa = \log(K+1) / \log((n' - r_E) n) \approx 0.570$–$0.579$ and $\omega(1, \kappa, 1) \approx 2.058$–$2.062$ (WXXZ, SODA 2024; ADWXXZ, SODA 2025). This gives 139.12, 202.83 and 267.51 bits (9.0, 11.7 and 13.6 bits below the standard cost of Bardet et al., 2020). These are the "fast MM" values in Table 4. Reaching the Krylov limit $1 \cdot (r_E + 1) M^2$ (138.41, 202.07 and 266.73 bits) needs only a dual exponent $\alpha \ge 0.578$, not $\omega = 2$.
   - *Plücker ideal and Schur modules.* On $\mathrm{Gr}(2, 5)$, bi-degree $(d_c = 2, b = 1)$ modulo $I_{\text{Plücker}}$ maps the equations onto $S_{(2^r, 1)}$ with hook-length ratio $\frac{d_c (n' - r)}{r + d_c}$. It solves an underdetermined case ($n = 6$, $K = 8$, nullity 1). However, $\dim H^0(\mathrm{Gr}, \mathcal{O}(d_c))$ grows faster than the column reduction: 39.6, 64.6 and 92.1 bits worse at $b = 1$. Degree $d_c = 1$ is always better than $d_c \ge 2$. Mixed $(r+2)$-minors add no independent equations.
   - *Ciphertexts reveal no information beyond the public key.* For all $Z \in \mathcal{M}^\perp$, $\langle Z, C^{(t)} \rangle = \langle Z, E^{(t)} \rangle$ (checked in 100 of 100 trials). Any number of ciphertexts can therefore be simulated from the public key alone.
   - *Other approaches ruled out:*
     - Toeplitz or Hankel displacement compression (full rank in 50 of 50 trials);
     - Kronecker separability (Schmidt rank $= n'$);
     - bilateral left-and-right Support Minors (block diagonal);
     - dual MaxMinors (underdetermined by 75.1 to 171.9 bits);
     - combinatorial GRS or AGHT (54.5 to 98.3 bits worse than plain Support Minors even with Grover: 194.0, 276.3 and 366.0 bits);
     - punctured-column rank-drop hybrids (52.4 to 115.2 bits worse with Grover);
     - unrestricted Double-KKM (gain below 0.001 bits);
     - Frobenius homogenization with $C^{-1}$ (gain of at most 0.013 bits).

### 4.5 Search-to-Decision and Public Key Compression

These results use [s2d_and_compression.py](../analysis/s2d_and_compression.py) and [fullrank_s2d_r3.py](../analysis/fullrank_s2d_r3.py), with Lean theorems 45 to 48.

- **Search-to-decision at $r = 3$ ($n = 3o$, $K \approx 2o$).** Consider the hybrid chain $\mathcal{H}_{o,o} \to \dots \to \mathcal{H}_{o,2} \to \mathcal{H}_{o,1} \approx \mathcal{U}$, indexed by subspace dimension. $\mathcal{H}_{o,1}$ is statistically uniform (excess $-311$ at level 1). $\mathcal{H}_{o,2}$ is already statistically far from uniform (excess $+4{,}788$ constraints, $\mathrm{TV} > 1 - 2^{-38{,}168}$).
  - *Constant-dimension distinguishers.* For any distinguisher at constant $d^\ast$, including $\mathcal{H}_{o,2}$ against uniform, there is a polynomial-time search-to-decision reduction with cost $O(n q^{d^\ast})$. It shrinks $\mathcal{H}_{o,o}$ to $\mathcal{H}_{o,d^\ast}$ with $T_v(M_i) = M_i + u_i v^T$ (Lean Theorem 46) and then applies the partial-key-leakage attack of Section 4.4, item 5. We ran the reduction end to end at $d^\ast = 2$, $r = 3$, and it recovered the full $(O_L, O_R)$.
  - *Full-rank distinguishers.* For a distinguisher that works only at $d^\ast = \Theta(o)$, we analyzed four mechanisms:
    1. Ambient lifting $[M_i \mid M_i x]$ is a $\mathrm{GL}_{n+1}$ column operation. It gives dimension $o + 1$ for both $x \in O_R$ and $x \notin O_R$, so it gives no information.
    2. The dual left annihilator $U_x = \ker(L(x)^T)$ already gives a polynomial-time membership test without a decision oracle ($\dim = o$ against $\dim = 1$). The remaining obstacle is bit extraction without an $\mathcal{H}_{o,o-1}$ oracle.
    3. Shared rank-$s$ perturbations preserve the subspace with probability exactly $q^{-s \cdot d^\ast}$. At $s = 1$ and $d^\ast = o$ this is $2^{-414.5}$, $2^{-605.8}$ and $2^{-813.1}$ for levels 1, 3 and 5 (Lean Theorem 45).
    4. $\mathrm{GL}_n \times \mathrm{GL}_n \times \mathrm{GL}_K$ preserves $(o, d^\ast)$ (Lean Theorem 47). This gives worst-case to average-case self-reducibility within $\mathcal{H}_{o,d^\ast}$, but no black-box link between dimensions.
    5. *Formal black-box separation against sharp-threshold oracles* (Lean Theorems 86–87: `affine_perturbation_preserves_full_rank_iff`, `sharp_oracle_blackbox_query_lower_bound`). Any affine group-plus-perturbation query $M' = P^T (\sum_j r_j M_j) Q + \Delta$ preserves full $(o, o)$ orthogonality iff $(O_L')^T \Delta O_R' = 0$. Unlike LWE (where a canonical coordinate basis allows testing one secret entry $s_j$ in $O(q)$ queries), $\mathrm{GL}_o$ basis invariance couples all $o$ columns of $S_R$ into every functional $v \in O_R^\perp$, so even a correct single-entry guess drops $(o, o) \to (o, o - 1)$. Consequently, any black-box reduction with access only to a sharp-threshold oracle $\mathcal{O}_{\text{sharp}}$ (returning 1 on $\mathcal{H}_{o,o}$ and 0 on $\mathcal{H}_{o,d}$ for $d < o$) needs $\Omega(\epsilon q^o)$ queries for success probability $\epsilon$. Eliminating `Dec-BipSS` at $r = 3$ would therefore require a non-black-box or non-sharp reduction.
- **Lower bound on public key size.** An exact counting argument (Lean Theorem 48) shows the following. Any unstructured seed compression `Expand(pk_seed, aux)` needs $|\mathsf{aux}| \ge K o^2 \log_2 q$ bits when $(O_L, O_R)$ is independent of `pk_seed`. Petzoldt compression meets this bound. If key generation is unrestricted, the bound is $|\mathsf{aux}| \ge (K o^2 - 2ov) \log_2 q$ bits. At level 1 this is 255.2 KB, or 95.7% of the 266.7 KB key.
- **Smallest public key at 128 bits.** Under the design rule of Section 4.1 over $\mathbb{F}_{256}$ (and over $\mathbb{F}_{251}$: `param_search.py` finds the same sets in both fields), the level-1 set (266.7 KB) is the smallest public key. Relaxing the rule shows what each part costs: a 5-bit margin gives 241.7 KB, and an ML-KEM-like DFR with a 5-bit margin gives 186.0 KB ($o = 46$, $K = 90$, $r_E = 38$). `s2d_and_compression.py` uses its own cost model with a 128-bit target and no margin. Under $\mathrm{DFR} \le 2^{-192}$ it finds 188.7 KB as the smallest key over all fields ($q = 127$; 199.9 KB over $\mathbb{F}_{251}$), and 155.5 KB without a DFR target ($q = 127$).

### 4.6 Open Challenge Ladder

`crates/bivine-kem/examples/challenge_ladder.rs` generates 11 public challenges, listed in [challenges/manifest.txt](../crates/bivine-kem/challenges/manifest.txt). Their estimated post-quantum security is 30.6, 37.0, 47.6, 56.0, 66.3, 85.5 ($b = 2$), 106.4, 132.4, 140.0 (`BiVine-KEM-128`), 203.7 (`BiVine-KEM-192`) and 268.3 bits (`BiVine-KEM-256`). The 30.6-bit tier is for calibration; `high_bit_attacks` solves it in about 12 s. Solutions can be verified against public commitments, for shared-secret recovery (`--check-ss`) and for key recovery (`--check-key`), without the secret key.

---

## 5. Implementation

The Rust crate `crates/bivine-kem` has no dependencies and no C code. It provides:

- **Build variants:** `no_std` without allocation (`--no-default-features`), with `alloc`, with `std`, and with `parallel`.
- **SIMD and hashing:** NEON (ARM64) and AVX2 (x86-64) kernels. Public matrices are expanded with 2-way hardware SHA3 on ARMv8.2-A, or 4-way AVX2 Keccak on x86-64.
- **Key types:** 97-byte seed secret keys, re-expanded on load, and optional pre-expanded keys. Secret keys and XOF states are erased when dropped.
- **One decapsulation core:** `decaps`, `decaps_expanded` and `decaps_baremetal` call `decaps_core` (`src/decaps_core.rs`), which allocates nothing and takes the public matrices through a two-method interface. The constant-time RREF and solver exist once, there; `linalg::Matrix` wraps them.
- **Optimization barriers:** values that must not be merged or recombined by the compiler (masking shares, duplicated fault checks, CT masks) pass through `ct::opaque`, an empty inline-assembly block with a register operand, instead of `core::hint::black_box`, which Rust documents as best effort only.
- **PKE:** HPKE (RFC 9180) base mode, with SHA-256, HMAC, HKDF and ChaCha20-Poly1305 written in the crate and checked against the RFC test vectors.

### 5.1 Side-Channel and Fault Countermeasures

**Constant time.** The plain decapsulation has no secret-dependent branches or memory accesses. The tools that check this are:

- **`dudect`:** a Welch $t$-test of valid against invalid ciphertexts (`cargo run --release -- --dudect`; threshold 4.5). For the shared decapsulation core, three runs at a load average of about 6 gave $|t|$ between 0.60 and 1.79 at `BiVine-Toy` and between 0.02 and 0.35 at level 1; single-threaded, 0.30 and 0.02. Masked decapsulation gave $|t|$ between 0.17 and 0.82 (Toy and level 1, streaming and pre-expanded), and at most 0.73 single-threaded.
- **`scripts/audit_asm.py`:** an assembly audit. It finds no division instructions on x86-64 and ARM64. On Cortex-M3 it also finds no `UMULL`/`UMLAL` that touch secret data, because these instructions have variable latency on that core. On 32-bit targets, the field product is a carry-less multiply built from masked 32-bit `MUL`s, and the constant-time solver builds its byte masks with shifts (the audit caught LLVM folding a 64-bit shift-and-subtract back into a multiply, which a barrier now prevents). On every target it also applies constant-time rules to every function (`scripts/ct_audit.py`):
  - no memory address computed from loaded data, followed through registers and flags;
  - no gathers;
  - no 256- or 512-byte tables;
  - no load or store predicated on data (Cortex-M3);
  - no branch on a single bit of data.

  Five named exceptions apply, each on data that is public. Each run includes a negative self-test that the rules must catch. On Cortex-M3 a second build with `alloc` (the KEM, HPKE and masked decapsulation) gets the multiply rule and rules A–E as well, and every target fails if a masked gadget that takes a share triple by value is called out of line.
- **Data-independent timing on Arm.** Keygen, encapsulation, decapsulation, the masked and bare-metal paths, the AEAD and HPKE set `PSTATE.DIT` (FEAT_DIT) for their duration, worker threads included, and restore it afterwards. Apple targets have FEAT_DIT at compile time; elsewhere `std` detects it at run time. On Apple M3 and later DIT also turns off the data memory-dependent prefetcher (the GoFetch channel). On x86-64 the same guard uses Intel's user-mode DOITM instructions (`RDDOITM`, `SETDOITM`, `WRDOITM`, enumerated by `CPUID.(7,1):ECX[10]`) when the processor has them. They take effect only if the operating system enables them, so the guard checks that the bit was actually set; on processors with only the older, kernel-controlled DOITM it does nothing. `audit_asm.py` also checks the x86 assembly against Intel's list of DOIT instructions (rule G) and for shift counts that depend on data (rule F).

**Masked decapsulation** (`decaps_masked_dfa`, `crates/bivine-kem/src/masked.rs`). Internal red-team rounds found three implementation weaknesses, and we fixed them:

- a DPA leak of the unmasked FO values `solve_ok` and `r_hat` (attack 41);
- a single-bit glitch oracle on `fo1_0` (attack 69);
- an unmasking of `s_rej` in `verify_share_mac_ct` (attack 87).

The decapsulation then moved to second-order masking. All masked code is generic in the number of shares $D$, with $(D-1)$-SNI gadgets and $D(D-1)/2$ pair masks per ISW gadget: $D = 3$ (2-SNI) is the default, and $D = 5$ keeps second-order security when a leakage sample combines two values (see *Leakage model limits* below). The main elements, described for $D = 3$, are:

1. **Masking.**
   - The secret matrices $S_L$, $S_R$, $T_L$ and $T_R$ use 3-share additive masking, and $s_{\text{rej}}$ uses 3-share Boolean masking. Shares are refreshed with 3-mask 2-SNI refresh gadgets (Barthe et al.).
   - The projection, the $\mathrm{GL}_o \times \mathrm{GL}_o$ blinding and the RREF use ISW gadgets.
   - The linear solve uses a dummy-blended, 3-share right-hand side. Before the projected system is unmasked, it is multiplied on the right by two independent random invertible $K \times K$ matrices, one share at a time. A rank-deficient system then reveals only its rank, not its row space.
   - Over $\mathbb{F}_{256}$ the additive shares of an element are XOR shares of its byte, so the arithmetic and Boolean sharings coincide and no A2B or B2A conversion is needed (v3.0 used a bitsliced mod-251 A2B and a Kogge–Stone B2A). Bit-slicing for the Boolean gadgets is done one share at a time and then refreshed. Pivot inverses and nonzero tests use $a^{254}$ and $a^{255}$ from a Rivain–Prouff chain: squarings are linear and applied share by share, and the five multiplications are ISW multiplications with a refreshed operand. Hashing uses a 3-share masked SHAKE256, and output selection uses 3-share `SecMux_32` gadgets.
2. **Shuffling.** A fresh random permutation orders the MAC row checks and the loops over $0, \dots, K-1$ in every call. It comes from a bitonic sorting network over random keys and never acts through a memory index: per-index data (the R blocks, the solver's columns, $\hat{r}$) is kept in processing order and moved by replaying the network's swaps, so neither cache timing nor the address bus reveals the order. Masked decapsulation regenerates the public matrices in processing order even when a pre-expanded key is available, because reading them at the permuted index would reveal the order to an address-observing attacker. (v3.1 first used Fisher–Yates, whose swaps at a secret index and `u128` multiply leaked the permutation.)
3. **Fault countermeasures.**
   - **Integrity checks:** a 3-share homomorphic share-MAC and a 3-share Freivalds check.
   - **FO zero check:** the check that $\hat{E}$ matches is encoded three times: a primary OR, a duplicate OR, and a complemented AND (Lean Theorem 79). Two independent A2B passes compute the encodings, the second on a re-shared copy, and public lane counters check that both passes ran to completion. The share loop that computes $D = U'V'^T - \hat{E}$, which all three encodings read, starts from a non-zero sentinel and has its own lane counter. A single common-mode fault, such as a loop abort, therefore cannot make all encodings agree.
   - **Control flow:** a 3-share masked control-flow sponge covers all five pipeline stages and folds any deviation into the output. It also absorbs public progress counters and compares them with the expected counts, so it checks loop completion and not only stage order.
   - **Output selection:** two 3-share `SecMux_32` gadgets select the output. The reject selector is computed independently, not as the complement of the accept selector (Lean Theorem 80; Theorem 80b proves that the complement design has a single-fault bypass).
   - **Late check:** a final consistency check compares every duplicated selector input. Whether a fault is detected then does not depend on secret kernel or rank bits (Lean Theorem 80c). Faults on the AND/OR gate outputs of the selectors remain a residual channel, conditioned on the result of the other branch. Detection by duplication cannot close this channel.
   - **Infective poison:** on a fault, the output is replaced by `fold(D) ⊕ (R ∧ [D ≠ 0])`, where $R$ is fresh mask randomness. This value is uniform and cannot cancel for $D \neq 0$ (Lean Theorem 81).
4. **Key handling.** Mask randomness is bound to a per-key call counter, so reused caller entropy does not repeat a mask stream. Callers can persist the counter across reloads. `MaskedSecretKey::from_bytes` verifies both the homomorphic share-MAC and trapdoor consistency ($O_L^T M_i O_R = 0$ across all $K$ public matrices via a 3-share masked Freivalds check with 17, 25 or 33 rounds at levels 1, 3 and 5, soundness error $< 2^{-135.9}$, $2^{-199.8}$ and $2^{-263.8}$) in masked form, rejecting forged keys with mismatched `(S_L, S_R, pk)` without unmasking any secret share. All refresh sites (`isw_refresh_fp`, `sec_refresh_u64`, `refresh_shares` and the inline masked comparisons) use one wire order: share $i$ first applies the mask it shares with share $(i + 1) \bmod D$, then the others in index order, with a barrier between steps. For $D = 3$, share 1 applies `r12` before `r01`. Thus no pair of intermediate wires cancels `r01`. This is defence in depth. A wire pair that gives `a[0] + a[1]` does not give the secret, because `a[2]` stays uniform.
5. **Validation.** The validation steps are:
   - single-fault, double-fault and stage-skip fault tests;
   - leakage tests on the gadgets' own wires, recorded under `#[cfg(test)]` (release code is unchanged): the distribution of every wire must not depend on the secret (first order), nor the joint distribution of every pair of wires of the inversion chain (189 wires, 6-bit projections of each, 4,096-bin joints) and of every fold step of the zero check (the bit positions the fold combines). The tests use fixed-versus-fixed classes, deterministic seeds and chi-square bounds at a family-wise false-alarm rate of $10^{-6}$. Each of three broken variants fails them: the inversion computed in the clear (statistic 1,305 times the bound), an ISW multiplication without the refresh of its second operand (3.6 times), and the zero-check fold without the refresh of its shifted copy (3,600 times); the real code stays below 0.95 of the bound. A Hamming-weight TVLA on the same recorded wires is kept as well. (The earlier TVLA measured only gadget outputs and could not detect either of the first two variants.);
   - the Cortex-M3 transition-leakage simulation of the compiled gadgets with 3 and 5 shares (see *Leakage model limits*);
   - an exhaustive instruction-skip campaign on the compiled ARM64 binary (`scripts/binary_fi_audit.py`): every branch, compare and select instruction of the main body and of every outlined closure and helper on the decision and MAC paths is replaced by a `NOP` in turn, under an FO-invalid ciphertext and under a corrupted secret share. No run released a key or bypassed the share-MAC in 4,564 runs (see below for the oracle).

**Unmasked decapsulation core** (`crates/bivine-kem/src/decaps_core.rs`). The plain, pre-expanded and bare-metal decapsulations are constant time but not masked. Their shared core has these fault protections:

- a redundant FO decision: two independent re-encryption checks with loop counters, an independent reject selector, two output multiplexers (one driven by each selector) whose results are compared, and an infective fallback to the rejection key;
- in the bare-metal API, a `ValidatedSecretKey` token issued by `expand_sk_baremetal`, which is checked again on every call and also folded into both fault masks, so skipping its early return does not release the shared secret.

The same exhaustive campaign runs on the core through all three entry points, with the core's own functions and the shared solver and public passes included in each: 4,140 runs, none of which released the accepted key. The oracle is an FO-invalid ciphertext $C' = \sum_i r_i M_i + U V'^T$: it decodes to the encapsulated $r$ and fails the re-encryption check, so the only key a faulted decapsulation could wrongly release is $H(\mathsf{SS}, \mathit{pk\_hash}, r, C')$, which the harness knows. A run counts as critical if it outputs that key or at least 4 of its bytes in place. (A tampered ciphertext compared against the original key would not work as an oracle: the shared secret hashes the ciphertext, so even a full FO bypass could not reproduce the original key.) As a check of the harness, replacing the core's redundant decision by a single branch makes the campaign report two bypasses, at that branch and its compare. In the masked campaign, 3 of 2,282 skips changed the returned key without matching the accepted key; the campaign records them separately. These are single-instruction skips on one toy-size binary; multi-fault and data faults are covered only by the source-level fault tests.

**Leakage model limits.** The masking proofs and the leakage tests use the value probing model (the TVLA its Hamming-weight version). They see only wires that the gadgets record, and they do not cover these effects:

- *Transitions.* A loop over shares can load share 1 into the register that held share 0, a store can replace one share with another in memory, two consecutive loads put two shares on the bus one after the other, and LLVM may keep two shares of a small array in one register (`orr r0, r1, r2, lsl #8`). Each gives a leakage sample that depends on two shares, and with 3 shares a second-order attack then needs only one more sample. Source code cannot control any of this. The masked code is therefore generic in the share count, and `MaskedSecretKey5` (5 shares) is second order also when every sample combines two values, since two samples then see at most four of the five shares. `scripts/leakage_sim.py` measures this on the compiled Cortex-M3 code: it emulates each gadget with Unicorn (memory accesses decoded from the instructions and checked against their effect, outputs checked against a second emulator) and models every cycle as the Hamming distances of the ALU operand buses, the written register (old and new value), and the memory bus and memory cell (previous and new word), then runs fixed-versus-fixed $t$-tests at first order, second-order univariate and second-order bivariate over all sample pairs (Bonferroni thresholds at a family-wise false-alarm rate of $10^{-3}$, $2^{14}$ traces per class, $2^{12}$ for the long zero check). No gadget leaks at first order with either share count. All 14 gadgets leak at second order with 3 shares (bivariate $|t|$ between 29 and 178 against thresholds of 5.7 to 6.9; 11,723 for the zero check, where two noise-free one-bit samples together hold all three shares of the result bit), and none does with 5 shares (largest 5.9 against 7.2). Two positive controls, one that unmasks a value and one that only overwrites share 0 with share 1 in a register, are both caught. The model ignores glitches and pipeline effects beyond one register write per cycle, and a real device still has to be measured.
- *Register packing.* A review of the GF(2⁸) port found that gadgets taking a share triple by value were called out of line, and the calling convention passed all three shares in one register, so one probe gave the secret. The gadgets are now always inlined, and `audit_asm.py` fails on any out-of-line call to them. The same review found a second-order leak of the FO flag in the OR/AND fold of the zero check: two partial products of one ISW gadget held all three shares of a bit, because the shifted copy was not refreshed. It is refreshed now. Neither leak was visible to the TVLA test of the time, which measured only the outputs of refreshed gadgets; the wire-level tests above now fail on the fold leak.
- *Threads.* With the default `parallel` feature, Pass 1 runs on several threads. Each thread processes all three shares of its own columns, so no thread pair processes shares of the same value. The power of all cores adds on one supply rail. For a side-channel evaluation, build without `parallel`.

**Scope.** All side-channel and fault results above come from simulation and software tests. They are not hardware measurements. A certified secure element also needs hardware countermeasures, such as an active shield, dual-rail logic, sensors and a certified TRNG, and accredited laboratory testing.

### 5.2 Benchmarks

We measured with `cargo run --release` in `crates/bivine-kem`, using Rust 1.101 and the default features, on an Apple M5 Pro, 15-core (ARM64, NEON, hardware SHA3). With the `parallel` feature, key generation, encapsulation and decapsulation use several threads. Each value is the best of four runs of `bench/compare.py`, interleaved with the last $\mathbb{F}_{251}$ version, at a load average of about 4 to 17; differences of a few percent between runs are noise. "Stream" expands the public matrices from the seed during each call. "Pre-exp." uses a pre-expanded key. Table 8 gives the same benchmark on x86-64.

**Table 6.** Sizes.

| Parameter set | Public key | Ciphertext | Secret key | Shared secret |
|---|---:|---:|---:|---:|
| `BiVine-Toy` (testing only) | 2.0 KB | 0.9 KB | 97 B | 32 B |
| `BiVine-KEM-128` | 266.7 KB | 23.8 KB | 97 B | 32 B |
| `BiVine-KEM-192` | 857.4 KB | 50.8 KB | 97 B | 32 B |
| `BiVine-KEM-256` | 2,052.4 KB | 91.4 KB | 97 B | 32 B |

**Table 7.** Apple M5 Pro (15-core). Times in milliseconds (stream / pre-exp.).

| Parameter set | KeyGen | Encaps | Decaps | Masked decaps | Masked, 5 shares | Bare-metal decaps |
|---|---:|---:|---:|---:|---:|---:|
| `BiVine-Toy` | 0.13 | 0.03 / 0.01 | 0.14 / 0.05 | 2.15 / 1.99 | 5.50 | 0.16 |
| `BiVine-KEM-128` | 1.80 | 0.91 / 0.21 | 1.90 / 1.52 | 35.6 / 35.9 | 95.0 | 6.13 |
| `BiVine-KEM-192` | 4.84 | 2.23 / 0.55 | 4.58 / 4.15 | 83.0 / 84.3 | 221.1 | 18.7 |
| `BiVine-KEM-256` | 10.20 | 4.78 / 1.03 | 8.90 / 9.21 | 164.1 / 166.8 | 436.7 | 43.8 |

Bare-metal decapsulation runs on one core with the `no_std` API. Best of four runs interleaved with the last $\mathbb{F}_{251}$ version (`bench/compare.py --baseline`), over which GF(2⁸) is 32–34% faster in keygen, 33–37% in encaps, 51–52% in decaps and 60–63% in masked decaps at levels 1–5 (masked decapsulation includes the oblivious shuffle, which costs 3–7%). `BiVine-Toy` keygen is slower than over $\mathbb{F}_{251}$ (0.06 ms): its rows ($o = 10$) are shorter than one vector and take the scalar path. The 5-share column (`MaskedSecretKey5`, streaming) comes from a later run against the commit before the share count became generic. It is about 2.7 times the 3-share time, close to the ratio $25/9$ of the share products. In that run the generic 3-share code was 2% slower than the hand-written one (35.0 ms at level 1).

**Table 8.** x86-64: GitHub Actions runner, Intel Xeon 6973P-C (4 vCPUs of a shared VM; AVX2, GFNI). Times in milliseconds (stream / pre-exp.), best of four runs. The figures are indicative: the VM is shared, run-to-run spread was up to 22% (the run predates the oblivious shuffle, which made masked decapsulation 3–7% slower on the M5), and the runner type varies between runs (the last $\mathbb{F}_{251}$ run used an AMD EPYC 9V45, so the two are not comparable; `bench/f256_kernels/condition4.md` has a controlled x86 comparison).

| Parameter set | KeyGen | Encaps | Decaps | Masked decaps | Bare-metal decaps |
|---|---:|---:|---:|---:|---:|
| `BiVine-Toy` | 0.31 | 0.05 / 0.01 | 0.26 / 0.13 | 4.03 / 3.70 | 0.30 |
| `BiVine-KEM-128` | 5.76 | 1.93 / 0.36 | 3.97 / 2.26 | 67.9 / 66.0 | 10.4 |
| `BiVine-KEM-192` | 18.41 | 5.50 / 0.97 | 10.48 / 6.12 | 154.2 / 150.1 | 31.7 |
| `BiVine-KEM-256` | 48.25 | 12.55 / 2.11 | 22.83 / 13.09 | 299.7 / 293.5 | 73.9 |

On the same parameters and in interleaved runs, moving the plain decapsulation onto the shared core with the redundant FO decision cost between 1% and 22% (best of three); KeyGen and Encaps, which did not change, moved by up to 17% in the same runs, so part of that is noise. Masked decapsulation became 3–14% faster, because the share barriers are now inline instead of out-of-line calls.

---

## 6. Machine-Checked Proofs

The Lean 4 project in `lean/` (`BiVineProof`, Lean v4.35.0) proves 109 theorems in 18 modules, with no `sorry` and no custom axioms. Run `cd lean && lake build` to check them.

- **79 theorems** are constructive results: algebra, field arithmetic, rank counting, probing security of the masking gadgets, fault soundness, finite game hopping, black-box full-rank S2D obstruction, and a finite-dimensional QROM one-way-to-hiding (O2H) lemma.
- **8 theorems** in `SecurityComposition.lean` and `QROMFO.lean` compose these results into scheme-level bounds.
- **22 theorems** in three `GF256` modules carry the field-generic results over to $\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(x^8+x^4+x^3+x+1)$, the field of the implementation since v3.1 ([`analysis/f256_evaluation.md`](../analysis/f256_evaluation.md)). The $\mathbb{F}_{251}$ modules (the instance in `EndToEndComposition.lean`, `Field251Barrett.lean`, Theorems 77 and 78) describe v3.0 and are kept. The field axioms are proved structurally (both products are $\mathbb{F}_2$-linear, so they need checking only on basis bytes), without `native_decide`.

**Table 9.** Lean modules.

| Module | Main theorems | Content |
|---|---|---|
| `MatrixAlg.lean` | `bivine_keygen_orthogonality`, `bivine_projection_cancels_signal` | $O_L^T M_i O_R = 0$ and $O_L^T C O_R = O_L^T E O_R$ over any commutative ring. |
| `DualKernelRecovery.lean` | `right_kernel_exact_recovery`, `left_kernel_exact_recovery`, `dual_branch_unique_recovery`, `fo_reencryption_equivalence` | Exact recovery on both kernel branches; the FO check is equivalent to re-encryption. |
| `SecurityComposition.lean` | `bivine_kem_cpa_composition`, `bivine_kem_multi_challenge_composition`, `kem_dem_pke_composition`, `pq_000067_scheme_composition`, `qpoly_advice_closure` | Hybrid bounds for `BiVine-KEM`, `BiVine-PKE` and post-quantum Note 000067, including the quantum advice budget. |
| `Attacks.lean` | `bilinear_dual_annihilation`, `single_product_sylvester_kernel`, `multi_ct_compound_rank1_annihilation` | The identities behind Theorems A and B and the multi-ciphertext attack. |
| `EndToEndComposition.lean` | `CommRing F251`, `bivine_end_to_end_correctness`, `bivine_pke_end_to_end_security`, `tensor_bilinear_commutativity` | Instantiates $\mathbb{F}_{251}$ and composes correctness and security. |
| `Field251Barrett.lean` | `f251_inv_chain_correct`, `barrett_u32_exact`, `barrett_u64_fold_exact`, `barrett_u16_exact`, `fold16_mod251_exact`, `fold16_mod250_exact`, `fo_branchless_check_soundness` | Field axioms for $\mathbb{F}_{251}$ (inversion by $a^{249}$), exact Barrett and 32-bit folding reductions, branchless FO check. |
| `ProbDFR.lean` | `dual_branch_product_independence`, `badMatCount_geom_bound`, `single_branch_failure_bound`, `dual_branch_dfr_squared_bound` | Rank counting over finite fields, independence of the branches, squared DFR bound. |
| `CTGJCorrectness.lean` | `row_elim_preserves_kernel`, `row_swap_preserves_kernel`, `row_elim_preserves_linear_sys`, `onehot_rref_kernel_sound`, `reduced_sys_unique_solution` | Correctness of the branchless RREF, nullspace and linear solver. |
| `QROMFO.lean` | `qrom_fo_ind_cca2_composition`, `qrom_o2h_ow_bound_composition`, `qrom_fo_ind_cca2_from_first_principles_o2h`, `qrom_fo_ind_cca2_dual_o2h_sharp` | 4-hop QROM IND-CCA2 composition. The DFR hop and the reprogramming hop both use the O2H bound of `QuantumO2H.lean`. |
| `Rank1S2D.lean` | `rank1_perturbation_preserves_subspace`, `rank1_perturbation_drops_dim_exact`, `rank1_hybrid_adjacent_gap` | Rank-1 hybrid transition and the gap between adjacent hybrids. |
| `MaskedDecaps.lean` | `masked_isw_projection_exact`, `blinded_kernel_exact_correspondence`, `homomorphic_share_mac_invariance`, `masked_freivalds_identity`, `masked_isw_freivalds_2share_exact`, `masked_proj_linear_solve_exact`, `masked_rref_row_update_exact`, `masked_dummy_blended_solve_exact` | Functional correctness of the masked projection, blinding, share-MAC, Freivalds check, RREF row update and dummy-blended solve. These are correctness results, not probing-security results. |
| `S2DAndCompression.lean` | `shared_rank_s_perturbation_preserves_subspace`, `shared_rank1_shrink_subspace_exact`, `group_action_preserves_bipartite_orthogonality`, `unstructured_pk_compression_counting_bound`, `affine_perturbation_preserves_full_rank_iff`, `sharp_oracle_blackbox_query_lower_bound` | The $q^{-s \cdot d^\ast}$ barrier, the shrinking operator $T_v$, group-action invariance, public key compression bound, and the $\Omega(\epsilon q^o)$ sharp-threshold black-box S2D separation. |
| `MaskedProbingSecurity.lean` | `isw_bool_and_1sni_probing_secure`, `isw_bool_and_3share_2sni_probing_secure` (76), `one_bit_b2a_3share_mod_q_exact` (77), `a2b_3share_mod251_two_step_exact` (78), `triple_encoded_fo_dual_fault_and_cfi_sound` (79), `independent_selector_single_fault_sound` (80), `complement_selector_single_fault_bypass` (80b), `late_check_post_flip_detection_secret_independent` (80c), `keyed_poison_uniform_and_noncancelling` (81), and others | First-order (1-SNI) probing security of the 2-share ISW and Boolean gadgets; second-order (2-SNI) probing security of 3-share Boolean AND (`sec_and3_u64`, Thm. 76) and 2nd-order joint uniformity of the 3-mask refresh (Thm. 77); algebraic exactness of the 3-share B2A (Thm. 77) and 2-step mod-251 A2B (Thm. 78) reductions (composite 2-probe security of the full A2B/B2A circuits is checked exhaustively in software); soundness of the fault countermeasures (Thms. 79–81). |
| `GF256.lean` | `gf256_ring_laws`, `gf256_inv_chain_correct`, `gf256_xtime_mul_exact`, `gf256_frobenius_additive` | $\mathbb{F}_{2^8}$ as a `CommRing`, inversion by $a^{254}$, shift-and-xor multiplication equals the carry-less product mod `0x11B`. |
| `GF256Composition.lean` | `field_pivot_step`, `f251_pivot_step`, `gf256_pivot_step`, `gf256_end_to_end_correctness`, `gf256_pure_matrix_fo_correctness`, `gf256_fo_branchless_check_soundness`, `gf256_onehot_rref_kernel_sound`, `gf256_reduced_sys_unique_solution` | A minimal `Field` class with instances for $\mathbb{F}_{251}$ and $\mathbb{F}_{2^8}$; the end-to-end, FO and RREF results over $\mathbb{F}_{2^8}$. |
| `GF256Masking.lean` | `gf256_xor_share_uniform_marginal`, `gf256_xor_3share_2probe_uniform`, `gf256_refresh_exact_uniform`, `gf256_refresh3_exact_2probe`, `gf256_isw_mul_exact_1probe`, `gf256_isw_mul3_exact_2probe`, `gf256_arith_shares_are_boolean_shares`, and others | XOR masking over $\mathbb{F}_{2^8}$: uniformity of 2- and 3-share sharings, refresh, 2- and 3-share ISW multiplication; arithmetic shares are Boolean shares, so no A2B/B2A conversion is needed. |
| `ConcreteGameHopping.lean` | `concrete_pmf_distinguishing_le_tv`, `concrete_pmf_data_processing`, `concrete_pmf_hybrid_telescope`, `concrete_pmf_bad_event_difference_lemma` | Game hopping over finite distributions: TV bound, data processing, hybrid telescoping, Shoup's difference lemma. |
| `QuantumO2H.lean` | `quantum_oracle_is_unitary`, `quantum_oracle_diff_bound`, `quantum_o2h_first_principles`, `quantum_measurement_diff_sharp`, `quantum_o2h_measurement_advantage_sharp`, and others | One-way-to-hiding in a finite-dimensional Hilbert space over $\mathbb{Z}[i]^N$, with the factor-2 bound of Ambainis–Hamburg–Unruh. |

The crate `crates/bivine-inlean` uses `inlean` 0.2.3 (Lean v4.36.0) to define 27 functions of `bivine-kem` in Lean and compile them into Rust, with no `sorry`, no custom axioms and no `native_decide` or `bv_decide`.

- *Field and gadgets* (`gf256.rs`, 12 functions): addition, `xtime`, the carry-less product `clmul8` and the reduction `reduce15` (each proved bit for bit equal to the specification), multiplication as their composition, the 13-multiplication inversion chain ($a \cdot a^{-1} = 1$ for $a \neq 0$), row elimination, a dot product, the 3-share refresh and ISW multiplication, the 3-share inversion and nonzero chain (its outputs recombine to $x^{-1}$ and to the nonzero indicator), and the nonzero sampler ($x \bmod 255 + 1$).
- *Masks and parameters* (`lib.rs`, 5 functions): constant-time select and zero/nonzero masks, the 3-share Boolean AND `sec_and3_u64`, and `Params::validate` with $K \le 254$.
- *Decapsulation core* (`gf256_gauss_jordan.rs`, 6 functions): the nullspace routine `ct_right_nullspace_fixed`, the column-major solver `ct_solve_colmajor` and `ct_solve_unique` built on it, the Step 2 projection $Y = O_L^T C O_R$ (proved exact), and the two halves of the fault-checked FO decision, `fo_decide` and `fo_output`.
- *Slices and selection* (`decaps_refinement.rs`, 4 functions): 3-share keyed poison, whole-slice `ct_eq` and `ct_select`, and the 3-share masked `SecMux` recombination of the shared secret.

For the column-major solver Lean proves soundness and completeness: a set flag means $Ax = b$ on every row, and the flag is set exactly when $A$ has full column rank and the system is consistent, in which case the solution is unique (`gfCtSolveColmajor_correct`; `gfCtSolveUnique_correct` for the row-major wrapper, where the zero padding rows drop out). For the nullspace routine it proves soundness only: every returned vector satisfies $Yw = 0$ whatever the flag, and a set flag means the first vector is nonzero. For the FO decision, Lean proves that without faults it returns the real key exactly when one branch's preconditions and re-encryption check both pass. When the honest decision is reject, no single fault releases the real key: the model allows an arbitrary corruption of any one of its 24 internal values, its 5 loop counters or the mux comparison, including forcing either fault mask to zero. A composition theorem (`gfDecapsTail_returns_key`) chains the nullspace flag, the two column-major solves, both re-encryption checks and the decision: an honest ciphertext whose kernel branch has full column rank and is solved by $r$ decapsulates to the key derived from $r$. The solver flag now follows from completeness; the nullspace flag is still assumed. Not proved: that the nullspace flag is set whenever the kernel is nontrivial, that Steps 2–3 build systems that $r$ solves with full rank, the SHAKE256 expansions, and two simultaneous faults inside the selector logic. The Rust code calls `fo_decide` and `fo_output` directly; for every function, that the Rust matches its Lean definition rests on differential tests: exhaustive over all bytes or byte pairs for the field kernels and masks (all 2¹⁶ inputs for `reduce15`), about 5,000 systems each for the nullspace routine and both solvers (odd strides and nonzero padding rows included), about 449,000 FO comparisons, and an end-to-end decapsulation assembled from the Lean models and compared with `decaps_core` on `BiVine-Toy` (honest and tampered ciphertexts, each fault hook) and `BiVine-KEM-128` keys. The Lean results are stored in `.inlean/`, so the crate builds without Lean; CI checks them against Lean. Whole-function refinement of the Keccak/XOF streaming and of the masked RREF inside `decaps_masked_dfa` remains future work.

---

## 7. Limitations

Are oil-and-vinegar schemes less safe than lattice-based or code-based schemes? In several ways, yes:

1. **No worst-case to average-case reduction.** For LWE, solving average-case instances solves worst-case lattice problems such as GapSVP and SIVP (Regev 2005; Peikert 2009). The secret subspace problem is an average-case assumption about a planted structure. In this respect it is closer to planted clique (Liu–Qiao–Tang–Zhang 2026).
2. **Algebraic attack surface.** Even without rings or cyclic structure, the planted subspace creates algebraic structure in exterior and Schur algebras. Attacks on it have improved several times: Kipnis–Shamir (1998), Beullens' intersection attack (2020), Ran's exterior wedge attack (2025), and the Schur–Macaulay attack of Merz and Ran (2026). Further progress is possible.
3. **Phase transitions and key size.** Secret subspace problems become polynomial at $r \le 2$ (non-commutative rank) and at $K = \Omega(v^2)$ (linearization). Public keys need $\Omega(n^3)$ field elements uncompressed, or $\Omega(K o^2)$ compressed. At level 1 this is about 267 KB, compared with 800 B for ML-KEM-512.
4. **Two new assumptions.** Practical sizes need two assumptions: decisional bipartite secret subspace and decisional MinRank with low-rank noise $UV^T$. Neither is the UOV assumption, and neither has been studied outside this project (Section 3.3). Encryption from search secret subspace alone (Note 000067) still needs $\lambda > 2^{2.6 \times 10^{13}}$, even after our improvements.
5. **Margins are relative to known attacks.** The parameter sets keep 10 bits above the cheapest attack we know how to cost (Section 4.1). That margin says nothing about attacks that exploit the bipartite structure in a way we have not found.

**Recommendation.** For deployment today, use ML-KEM, alone or in a hybrid with ECDH over P-384 or P-521, or use Classic McEliece. Both are much better studied than any oil-and-vinegar PKE.

**Value of this work.**

- Post-quantum cryptography benefits from assumptions outside lattices, in case lattice cryptanalysis improves.
- The bipartite secret subspace at $r = 3$ and $K$ close to $v$ removes the strongest known structural attacks on UOV (reconciliation, intersection and Pfaffian MinRank), and it squares the exterior and Schur–Macaulay complexity.
- The post-quantum version of Note 000067, with machine-checked proofs, shows that the search secret subspace assumption implies public-key encryption also against quantum adversaries.
