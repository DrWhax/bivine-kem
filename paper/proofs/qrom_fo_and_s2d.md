# Concrete QROM $\mathsf{FO}^{\not\perp}$ IND-CCA2 Bound and Single-Stage Bipartite Search-to-Decision Theorem

## 1. Concrete QROM $\mathsf{FO}^{\not\perp}$ IND-CCA2 Security Bound for `BiVine-KEM`

Let $\mathsf{PKE}_{\text{BiVine}}$ be the deterministic inner PKE underlying `BiVine-KEM`:
- Public key: $\mathsf{pk} = (M_0, \dots, M_{K-1}) \sim \mathcal{Z}_{\text{bip}}(o; n, K)$ over $\mathbb{F}_q$ ($q = 251$, $n = 3o$, $K = v = 2o$).
- Encryption of seed $m \in \{0, 1\}^{256}$ with random oracle $G$: derive $(r, U, V) = G(\mathsf{pk\_hash}, m)$ (1-shot fixed schedule), output $C = \sum_{i=0}^{K-1} r_i M_i + U V^T$ and $d = m \oplus H_{\text{mask}}(r, U V^T, C)$.
- Decryption: dual-branch branchless constant-time Gauss–Jordan recovery on $Y = O_L^T C O_R$ (and $Y^T$), unmasking $\hat{m}$, re-deriving $(r', U', V') = G(\mathsf{pk\_hash}, \hat{m})$, and checking `ct_has_full_col_rank(U') & ct_has_full_col_rank(V') & (r' == r_hat) & (U'(V')^T == E_hat)`.

### 1.1 Exact Injectivity / Unique-Decodability Bound
For a fixed public key $(M_0, \dots, M_{K-1})$ of full linear-space dimension $K$, two distinct pairs $(r, E) \neq (r', E')$ with $\mathrm{rank}(E), \mathrm{rank}(E') \le r_E$ collide iff $\sum_i (r_i - r'_i) M_i = E' - E$, which has rank at most $2 r_E$.
Since the number of $n \times n$ matrices of rank $\le 2 r_E$ is at most $q^{2 r_E (2n - 2r_E)}$ out of $q^{n^2}$ matrices, a union bound over all $q^K - 1$ nonzero linear combinations gives:
$$\gamma_{\text{inj}} = \Pr_{\mathsf{pk}}\!\left[\exists (r, E) \neq (r', E') : \sum_i r_i M_i + E = \sum_i r'_i M_i + E'\right] \le q^{K + 2 r_E (2n - 2r_E) - n^2}.$$
WAIT: Check the exponent for `BiVine-KEM-128` ($n = 168, K = 112, r_E = 44$):
- $2 r_E = 88$, $2 r_E(2n - 2r_E) = 88 \times 248 = 21{,}824$, while $n^2 = 28{,}224$!
- Exponent: $112 + 21{,}824 - 28{,}224 = -6{,}288$!
- Thus $\gamma_{\text{inj}} \le 251^{-6288} < 2^{-50{,}100}$ (and $< 2^{-75{,}000}$ for L3, $< 2^{-135{,}000}$ for L5)!

### 1.2 Exact Dual-Branch Correctness Bound ($\delta_{\text{DFR}}$)
Decapsulation fails on honest $(r, U, V)$ only if:
1. Either $U$ or $V$ fails 1-shot full column rank in $\mathbb{F}_q^{n \times r_E}$: probability $\le 2 \cdot \frac{q}{q-1} q^{-(n - r_E + 1)} < 2^{-990}$ (L1),
2. **BOTH** $O_L^T U$ AND $O_R^T V$ fail full column rank $r_E$ (independent events over $\Omega_1 \times \Omega_2$, formally proved in `BiVineProof.ProbDFR`): probability $\le \left(\frac{q}{q-1}\right)^2 q^{-2(o - r_E + 1)}$,
3. The $(3v \times K)$ overdetermined linear system ($3K$ equations in $K$ unknowns) drops rank: probability $\le q^{-(2K + 1)} < 2^{-1780}$.

Hence:
$$\delta_{\text{DFR}} \le \begin{cases} 2^{-207.2} & \text{BiVine-KEM-128 / 192 } (o - r_E = 12), \\ 2^{-271.0} & \text{BiVine-KEM-256 } (o - r_E = 16). \end{cases}$$

### 1.3 Concrete QROM IND-CCA2 Theorem
Applying the Jiang–Zhang–Chen–Wang–Ma (CRYPTO 2018) / Bindel–Hamburg–Hövelmanns–Hülsing–Persichetti (TCC 2019) QROM $\mathsf{FO}^{\not\perp}$ theorem (whose abstract game-hopping skeleton is machine-checked in `BiVineProof.QROMFO`):

**Theorem (Concrete QROM IND-CCA2 of `BiVine-KEM`).** *For any quantum adversary $\mathcal{A}$ making at most $q_G, q_H$ quantum random-oracle queries and $q_D$ classical decapsulation queries (with total hash queries $q = q_G + q_H + q_D$), there exists a quantum OW-CPA adversary $\mathcal{B}$ of comparable running time such that:*
$$\mathrm{Adv}_{\text{IND-CCA2}}^{\text{BiVine-KEM}}(\mathcal{A}) \le 2 q \sqrt{\mathrm{Adv}_{\text{OW-CPA}}^{\text{BiVine}}(\mathcal{B})} + 4 q \sqrt{\delta_{\text{DFR}}} + \gamma_{\text{inj}} + \frac{q_D}{2^{256}}.$$
Moreover, by our machine-checked `BiVineProof.bivine_kem_cpa_composition`, $\mathrm{Adv}_{\text{OW-CPA}}^{\text{BiVine}}(\mathcal{B}) \le \mathrm{Adv}_{\text{Dec-BipSS}}(\mathcal{B}_1) + \mathrm{Adv}_{\text{Dec-MinRank}}(\mathcal{B}_2) + 2^{-256}$.

**Concrete Evaluation at $q = 2^{64}$ (NIST QROM query budget):**
- For `BiVine-KEM-128` ($\delta_{\text{DFR}} < 2^{-207.2}$): $4 q \sqrt{\delta_{\text{DFR}}} < 2^{2 + 64 - 103.6} = 2^{-37.6}$ (negligible; and for `BiVine-KEM-256`, $4 q \sqrt{\delta_{\text{DFR}}} < 2^{-69.5}$!).
- The injectivity term $\gamma_{\text{inj}} < 2^{-50{,}100}$ is completely negligible.

---

## 2. Single-Stage Transpose-Free Search-to-Decision Theorem for Bipartite Secret Subspace

In Note `000067` (`proof-theorem.tex`), deriving a general (non-symmetric) operator $f(X) = \sum_{i=1}^6 A_i X B_i$ from symmetric/alternating UOV $\mathcal{Z}(o; n, K)$ required **two nested stages**:
- **Step 1 (`lem:search`):** Search-$\mathcal{Z}(o; n, K) \implies$ pseudorandomness of $\Phi_\kappa(L_w, \Gamma_w, H) = \sum_{w \in \{0,1\}} (A_w \bar{L}_w B + A_w \Gamma_w) + H B$ on **symmetric/alternating** $\bar{L}_w$ (shrinking $s_1 \to s_2 \le s_1^{1-3c}$).
- **Step 2 (removing transposes):** Uses Step 1 a *second* time to hide a transpose inside $Z$, incurring a second shrink $s_2 \to t \le s_2^{1-3c} \approx s^{1-6c}$ and **6** matrix products.

### Theorem (Direct Transpose-Free Operator from Bipartite Secret Subspace)
*Let $\mathcal{Z}_{\text{bip}}(o; n, K)$ be the distribution of $K$ uniformly random general (non-symmetric) $n \times n$ matrices over $\mathbb{F}_q$ vanishing on two independent uniform $o$-dimensional subspaces $O_L, O_R \subset \mathbb{F}_q^n$ ($O_L^T M_i O_R = 0$). Define the **bipartite operator** on arbitrary (non-symmetric) inputs $x = (L_0, L_1, \Gamma_0, \Gamma_1, H)$ with $L_w \in \mathbb{F}_q^{s \times s}$, $\Gamma_w \in \mathbb{F}_q^{s \times t}$, $H \in \mathbb{F}_q^{t \times s}$ and uniform key $\kappa = (A_0, A_1, B)$:*
$$\Phi^{\text{bip}}_\kappa(x) = A_0 L_0 B + A_1 L_1 B + A_0 \Gamma_0 + A_1 \Gamma_1 + H B.$$
*Then under the Search-$\mathcal{Z}_{\text{bip}}(o; n, K)$ assumption (exact analogue of Note `000067` Theorem 1 against classical or quantum circuits), $\mathcal{D}_{\text{bip}}(s, t, k)$ is pseudorandom for all $t \le s^{1-3c}$ and $k \le s^{g(1-c)}/2$—directly yielding a **4-product** transpose-free operator in a **single stage**, completely eliminating Step 2 of Note `000067`!*

**Proof Sketch:**
1. **Lifting without symmetry:** Fix $(O_L, O_R)$. Draw two independent uniform projections $\pi_L, \pi_R \in \mathbb{F}_q^{o \times n}$ (both invertible on $O_L, O_R$ with probability $> (1/4)^2 = 1/16$), yielding unique $U_L, U_R \in \mathbb{F}_q^{n \times o}$ with $\pi_L U_L = I_o$, $\pi_R U_R = I_o$. Set $J_L = \binom{I}{\pi_L}$ and $J_R = \binom{I}{\pi_R}$. The surjective map $\Lambda \mapsto J_L^T \Lambda J_R$ lifts each general $n \times n$ form $M$ to an $(n+o) \times (n+o)$ matrix $\Lambda = \begin{pmatrix} L & P \\ Q & \Lambda_{22} \end{pmatrix}$ with **unrestricted, general (non-symmetric)** $L \in \mathbb{F}_q^{n \times n}$ satisfying:
   $$-\Lambda_{22} = U_L^T L U_R + U_L^T P + Q U_R.$$
2. **Shift & Enlargement Identities:** For independent uniform $N_L, N_R \in \mathbb{F}_q^{v \times n}$ ($J_{N_L} = \binom{I}{N_L}$, $J_{N_R} = \binom{I}{N_R}$) and shift $\mathcal{S}^{\text{bip}}_{\kappa'}(L_w, \Gamma_w, H) = (L_w, \Gamma_w - L_w B', H - \sum_w A'_w L_w)$:
   $$\Phi^{\text{bip}}_{(A_w J_{N_L}^T, J_{N_R} B)}(x) = \Phi^{\text{bip}}_{(A_w, B)}(J_{N_L}^T L_w J_{N_R}, J_{N_L}^T \Gamma_w, H J_{N_R}),$$
   $$\Phi^{\text{bip}}_{\kappa + \kappa'}(\mathcal{S}^{\text{bip}}_{\kappa'} x) = \Phi^{\text{bip}}_\kappa(x) + \sum_w (A'_w \Gamma_w - A'_w L_w B') + H B'.$$
3. **Pairwise Independence & Bit-by-Bit Recovery:** The exact same Cauchy–Schwarz + Hoeffding reduction as `lem:search` recovers every entry of $U_L$ (and symmetrically $U_R$ by transposing inputs) with failure probability $\le b q^{n - v}$.
4. **4-Product Operator:** Stacking $\Gamma = \binom{\Gamma_0}{\Gamma_1}$ yields $\Phi^{\text{bip}}(X) = A_0 L_0 B + A_1 L_1 B + A \Gamma + H B$: **4 products** on arbitrary unstructured inputs $X$, single shrinkage $t \le s^{1-3c}$ (instead of $s^{1-6c}$), **zero transpose removal needed!** $\square$

### Exact Remaining Open Barrier for Un-Enlarged $\mathcal{Z}_{\text{bip}}(o; n, K)$
Notice why the Cauchy–Schwarz lifting reduction above does **not** directly prove Search-to-Decision for the *un-enlarged* distribution $\mathcal{Z}_{\text{bip}}(o; n, K)$ ($v = 0$):
- The pairwise-independence variance bound $W^2 \le q^{n-v} W$ requires embedding the $n \times n$ forms into strictly larger $(n + v) \times (n + v)$ forms ($v > n$) so that $\Pr[\ker(N - N') \neq \{0\}] \le q^{n - v}$ is exponentially small.

---

## 3. Exact $v = 0$ Rank-1 Hybrid Transition Theorem & Codimension-$d$ Membership Barrier

Can we attack the $v = 0$ Search-to-Decision problem directly on $\mathcal{Z}_{\text{bip}}(o; n, K)$ **without any dimension enlargement**? We prove an exact algebraic transition theorem (whose algebraic core is machine-checked in `BiVineProof.Rank1S2D`) that **completely resolves $v = 0$ S2D for low-index hybrids $d = O(1)$** and **pinpoints the exact black-box $\Omega(q^d)$ barrier for general $d = \Theta(o)$**.

### 3.1 The Subspace-Dimension Hybrid Family $\{\mathcal{H}_d\}_{d=0}^{o}$
For each $d \in \{0, 1, \dots, o\}$, define $\mathcal{H}_d$ over $(\mathbb{F}_q^{n \times n})^K$ by sampling a uniform $o$-dimensional left subspace $O_L \subset \mathbb{F}_q^n$, an independent uniform $d$-dimensional right subspace $O_R^{(d)} \subset \mathbb{F}_q^n$, and $K$ matrices $M_0, \dots, M_{K-1} \stackrel{\$}{\leftarrow} \{M \in \mathbb{F}_q^{n \times n} : O_L^T M O_R^{(d)} = 0\}$.
- $\mathcal{H}_o = \mathcal{Z}_{\text{bip}}(o; n, K)$ (real BiVine public key),
- $\mathcal{H}_0 = \mathcal{U}(n \times n)^K$ (uniform random matrices).

By `BiVineProof.rank1_hybrid_adjacent_gap`, any distinguisher $\mathcal{D}$ with advantage $\varepsilon$ between $\mathcal{H}_o$ and $\mathcal{H}_0$ has advantage $\varepsilon_d \ge \varepsilon / o$ on at least one adjacent pair $(\mathcal{H}_d, \mathcal{H}_{d-1})$ ($1 \le d \le o$).

### 3.2 Theorem (Exact Zero-Error $v = 0$ Rank-1 Hybrid Transition)
*Fix any instance $\mathbf{M} = (M_0, \dots, M_{K-1}) \sim \mathcal{H}_d$ with hidden subspaces $(O_L, O_R^{(d)})$, and fix any nonzero probe vector $b \in \mathbb{F}_q^n \setminus \{0\}$. Sample $a_0, \dots, a_{K-1} \stackrel{\$}{\leftarrow} \mathbb{F}_q^n$ and $P, Q \stackrel{\$}{\leftarrow} \mathrm{GL}_n(\mathbb{F}_q)$ independently and uniformly, and form the **un-enlarged ($v = 0$) rank-1 perturbed tuple**:*
$$\mathbf{M}'(b) = \bigl(P (M_0 + a_0 b^T) Q, \;\dots,\; P (M_{K-1} + a_{K-1} b^T) Q\bigr) \in (\mathbb{F}_q^{n \times n})^K.$$
*Then with **ZERO statistical error**:*
1. **If $b \in (O_R^{(d)})^\perp$ ($b^T O_R^{(d)} = 0$):** $\mathbf{M}'(b) \equiv \mathcal{H}_d$ identically.
2. **If $b \notin (O_R^{(d)})^\perp$ ($b^T O_R^{(d)} \neq 0$):** $\mathbf{M}'(b) \equiv \mathcal{H}_{d-1}$ identically!

**Proof.**
- *Case 1 ($b^T O_R^{(d)} = 0$):* By `BiVineProof.rank1_perturbation_preserves_subspace`, $O_L^T (M_i + a_i b^T) O_R^{(d)} = O_L^T M_i O_R^{(d)} = 0$ for all $i$. Since adding $a_i b^T$ translates $M_i$ within the linear space $\{M : O_L^T M O_R^{(d)} = 0\}$ on which $M_i$ is already conditionally uniform, $(M_i + a_i b^T)_i$ has the exact same conditional distribution given $(O_L, O_R^{(d)})$; re-randomizing by $(P, Q) \sim \mathrm{GL}_n(\mathbb{F}_q)^2$ yields $\mathcal{H}_d$ identically.
- *Case 2 ($b^T O_R^{(d)} \neq 0$):* The hyperplane intersection $O_R' := O_R^{(d)} \cap b^\perp$ has exact dimension $d - 1$. Pick $e_d \in O_R^{(d)}$ with $b^T e_d = 1$ so $O_R^{(d)} = O_R' \oplus \operatorname{span}(e_d)$. By `BiVineProof.rank1_perturbation_drops_dim_exact`:
  - $O_L^T (M_i + a_i b^T) O_R' = 0$ for all $i$, AND
  - $O_L^T (M_i + a_i b^T) e_d = O_L^T a_i$.
  Because $\operatorname{rank}(O_L) = o$ and $a_i \stackrel{\$}{\leftarrow} \mathbb{F}_q^n$ is independent uniform, $O_L^T a_i$ is independently uniform over $\mathbb{F}_q^o$. In a basis adapted to $(O_L, O_R' \oplus \operatorname{span}(e_d))$, every entry of $M_i$ *outside* the $o \times d$ zero block is already independently uniform, so adding the remaining entries of $a_i b^T$ leaves them jointly uniform and independent of $O_L^T a_i$. Thus $(M_i + a_i b^T)_i$ is conditionally uniform over $\{M : O_L^T M O_R' = 0\}$, and re-randomizing by $(P, Q) \sim \mathrm{GL}_n(\mathbb{F}_q)^2$ produces $\mathcal{H}_{d-1}$ with **zero statistical error**. $\square$

### 3.3 Consequences: Poly-Time $v=0$ S2D for $d = O(1)$ vs. Exact $\Omega(q^d)$ Black-Box Barrier
1. **Exact Poly-Time $v = 0$ S2D at Constant Hybrid Index $d = O(1)$:**
   Given an $(\mathcal{H}_d, \mathcal{H}_{d-1})$ distinguisher $\mathcal{D}$ with advantage $\varepsilon_d$, each probe $b \in \mathbb{F}_q^n$ acts as an **exact membership oracle for the $(n-d)$-dimensional annihilator $(O_R^{(d)})^\perp$** (distinguishing $b \in (O_R^{(d)})^\perp \Rightarrow \mathcal{H}_d$ from $b \notin (O_R^{(d)})^\perp \Rightarrow \mathcal{H}_{d-1}$ using $O(\varepsilon_d^{-2} \log n)$ independent fresh $(a_i, P, Q)$ trials!).
   Since $\Pr_{b}[b \in (O_R^{(d)})^\perp] = q^{-d}$, sampling random probes recovers a full basis $b_1, \dots, b_{n-d}$ of $(O_R^{(d)})^\perp$ — and hence recovers the **exact secret subspace $O_R^{(d)} = \ker([b_1, \dots, b_{n-d}]^T)$** — in $O(n \cdot q^d \cdot \varepsilon_d^{-2} \log n)$ queries with **zero dimension enlargement ($v = 0$)**!
   - For $d = 1$ (hidden rank-1 right annihilator against an $o$-dim left subspace): strictly polynomial time $O(n q \varepsilon_1^{-2} \log n)$!
   - For any $d = O(\log_q n)$: strictly polynomial time!
2. **Exact Black-Box $\Omega(q^d)$ Codimension-$d$ Membership Barrier for General $d = \Theta(o)$:**
   Why does this mechanism hit a fundamental barrier when $\mathcal{D}$ only distinguishes $\mathcal{H}_o$ from $\mathcal{H}_{o-1}$ ($d = o$)?
   - Any additive rank-$r$ perturbation $M_i \mapsto M_i + A_i B^T$ ($B \in \mathbb{F}_q^{n \times r}$) preserves $\mathcal{H}_o$ **if and only if** $\operatorname{col}(B) \subseteq O_R^\perp$, which holds with probability $q^{-r o}$ (exponentially small in $o$!).
   - Conversely, for any fixed $B$ outside the $q^{-r o}$-fraction good set, $\dim(O_R \cap \operatorname{col}(B)^\perp) = \max(0, o - r)$ drops identically to $\mathcal{H}_{\max(0, o-r)}$, revealing **zero information** about the orientation of $O_R$!
   - Therefore, any black-box $v = 0$ reduction using additive linear-subspace perturbations must hit a codimension-$o$ linear subspace $O_R^\perp \subset \mathbb{F}_q^n$ — an exact **$\Omega(q^o)$ black-box membership barrier**. Overcoming this barrier at $v = 0$ would require either (i) non-additive algebraic operations on the matrix pencil $(M_0, \dots, M_{K-1})$ (such as tensor contractions, which we proved fail below $K = (v+1)^2$) or (ii) dimension enlargement $v > n$ (as in Section 2's single-stage transpose-free theorem).

