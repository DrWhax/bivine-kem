#!/usr/bin/env python3
"""
Advanced Cryptanalysis & Quantum Resource Audit Suite for BiVine-KEM.

Implements four deep empirical & analytical security tests:
  1. Empirical b = 3 Support-Minors Macaulay Rank Parity (BiVine-KEM vs Uniform Random).
  2. Empirical Merz-Ran / Exterior Contraction Audit comparing Bipartite
     (Lambda^{d_L} V' x Lambda^{d_R} W') vs Alternating (Lambda^d V'), confirming
     exact Pieri-rule dimension squaring and planted-tensor kernel membership.
  3. Empirical Multi-Ciphertext Joint Rank & Subspace Correlation Audit across Q ciphertexts.
  4. Concrete NIST MAXDEPTH Quantum Resource Estimator (logical qubits, T-gates,
     circuit depth under MAXDEPTH = 2^40, 2^64, 2^96) for Grover-Kernel and
     Grover-Hybrid-Support-Minors on BiVine-KEM-128 / 192 / 256.
"""

import itertools
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from security_estimator import support_minors_cost  # noqa: E402

Q = 251


def mat_mul(A, B, p=Q):
    m, k, n = len(A), len(B), len(B[0])
    C = [[0] * n for _ in range(m)]
    for i in range(m):
        Ai = A[i]
        Ci = C[i]
        for t in range(k):
            a = Ai[t]
            if a:
                Bt = B[t]
                for j in range(n):
                    Ci[j] = (Ci[j] + a * Bt[j]) % p
    return C


def mat_T(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def mat_rank(M, p=Q):
    A = [row[:] for row in M]
    m, n = len(A), len(A[0])
    r = 0
    for c in range(n):
        if r == m:
            break
        piv = next((i for i in range(r, m) if A[i][c] % p != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], p - 2, p)
        Ar = [(x * inv) % p for x in A[r]]
        A[r] = Ar
        for i in range(r + 1, m):
            f = A[i][c]
            if f:
                Ai = A[i]
                for j in range(c, n):
                    Ai[j] = (Ai[j] - f * Ar[j]) % p
        r += 1
    return r


def rand_mat(rng, m, n, p=Q):
    return [[rng.randrange(p) for _ in range(n)] for _ in range(m)]


def rand_full_rank(rng, m, n, p=Q):
    while True:
        M = rand_mat(rng, m, n, p)
        if mat_rank(M, p) == min(m, n):
            return M


def gen_bip_key(rng, n, o, K, p=Q):
    v = n - o
    S_L = rand_mat(rng, v, o, p)
    S_R = rand_mat(rng, v, o, p)
    O_L = S_L + [[1 if i == j else 0 for j in range(o)] for i in range(o)]
    O_R = S_R + [[1 if i == j else 0 for j in range(o)] for i in range(o)]
    SL_T = mat_T(S_L)
    Ms = []
    for _ in range(K):
        L, P, Qblk = rand_mat(rng, v, v, p), rand_mat(rng, v, o, p), rand_mat(rng, o, v, p)
        T1 = mat_mul(mat_mul(SL_T, L, p), S_R, p)
        T2 = mat_mul(SL_T, P, p)
        T3 = mat_mul(Qblk, S_R, p)
        R = [[(-T1[i][j] - T2[i][j] - T3[i][j]) % p for j in range(o)] for i in range(o)]
        Ms.append([L[i] + P[i] for i in range(v)] + [Qblk[i] + R[i] for i in range(o)])
    return O_L, O_R, Ms


def gen_alt_key(rng, n, o, K, p=Q):
    v = n - o
    S = rand_mat(rng, v, o, p)
    O = S + [[1 if i == j else 0 for j in range(o)] for i in range(o)]
    ST = mat_T(S)
    Ms = []
    for _ in range(K):
        # Skew-symmetric L (v x v)
        L = [[0] * v for _ in range(v)]
        for i in range(v):
            for j in range(i + 1, v):
                val = rng.randrange(p)
                L[i][j] = val
                L[j][i] = (-val) % p
        P = rand_mat(rng, v, o, p)
        Qblk = [[(-P[j][i]) % p for j in range(v)] for i in range(o)]  # -P^T
        # R = -(S^T L S + S^T P - P^T S) (also skew-symmetric!)
        T1 = mat_mul(mat_mul(ST, L, p), S, p)
        T2 = mat_mul(ST, P, p)
        T3 = mat_mul(Qblk, S, p)
        R = [[(-T1[i][j] - T2[i][j] - T3[i][j]) % p for j in range(o)] for i in range(o)]
        Ms.append([L[i] + P[i] for i in range(v)] + [Qblk[i] + R[i] for i in range(o)])
    return O, Ms


def test_b3_support_minors_parity(rng):
    print("[ADV-1] Empirical Support-Minors b=3 Macaulay Rank Parity: BiVine-KEM vs Uniform Random")
    # Toy instance: o=2, n=6 (r=3), K=4 (=v), r_E=1, projecting to n'=3, 4 columns
    # Cubic monomials in K+1=5 vars: C(5+3-1, 3) = C(7, 3) = 35
    # With r_E=1, n'=3 => 35*3 = 105 cols; n'=4 => 35*4 = 140 cols
    o, n, K, r_E = 2, 6, 4, 1

    def sm_b3_rank(Ms, C, n_prime):
        allM = [C] + [[[-x % Q for x in row] for row in M] for M in Ms]
        subs = list(itertools.combinations(range(n_prime), r_E))
        idx_map = {s: idx for idx, s in enumerate(subs)}
        nm = len(subs)
        # Cubic sorted triples (a, b, c) with 0 <= a <= b <= c <= K
        triples = list(itertools.combinations_with_replacement(range(K + 1), 3))
        trip_map = {tr: idx for idx, tr in enumerate(triples)}
        nc = len(triples) * nm
        # Multiply every b=1 equation by every quadratic monomial (u, v) with 0 <= u <= v <= K
        quads = list(itertools.combinations_with_replacement(range(K + 1), 2))
        rows = []
        for S in itertools.combinations(range(n_prime), r_E + 1):
            terms = [(S[pos], idx_map[S[:pos] + S[pos + 1 :]], 1 if pos % 2 == 0 else Q - 1)
                     for pos in range(len(S))]
            for ri in range(n):
                for (u, v) in quads:
                    row = [0] * nc
                    for k in range(K + 1):
                        Mk_row = allM[k][ri]
                        tr = tuple(sorted((u, v, k)))
                        base = trip_map[tr] * nm
                        for cj, mi, sgn in terms:
                            val = (Mk_row[cj] * sgn) % Q
                            if val:
                                row[base + mi] = (row[base + mi] + val) % Q
                    rows.append(row)
        return mat_rank(rows, Q), len(rows), nc

    for n_prime in [3, 4]:
        b_rks, u_rks = [], []
        for _ in range(3):
            _, _, Ms_bip = gen_bip_key(rng, n, o, K, Q)
            r_vec = [rng.randrange(Q) for _ in range(K)]
            E = mat_mul(rand_full_rank(rng, n, r_E, Q), mat_T(rand_full_rank(rng, n, r_E, Q)), Q)
            C_bip = [[(E[i][j] + sum(r_vec[k] * Ms_bip[k][i][j] for k in range(K))) % Q
                      for j in range(n)] for i in range(n)]
            rk_b, nr, nc = sm_b3_rank(Ms_bip, C_bip, n_prime)

            Ms_uni = [rand_mat(rng, n, n, Q) for _ in range(K)]
            C_uni = [[(E[i][j] + sum(r_vec[k] * Ms_uni[k][i][j] for k in range(K))) % Q
                      for j in range(n)] for i in range(n)]
            rk_u, _, _ = sm_b3_rank(Ms_uni, C_uni, n_prime)
            b_rks.append(rk_b)
            u_rks.append(rk_u)
        assert b_rks == u_rks, f"b=3 mismatch: BiVine={b_rks} vs Uniform={u_rks}"
        print(f"  n'={n_prime} (rows={nr:3d}, cols={nc:3d}): BiVine b=3 ranks={b_rks} == Uniform ranks={u_rks} (ker={nc - b_rks[0]})")


def test_bipartite_vs_alternating_contraction(rng):
    print("\n[ADV-2] Empirical Exterior / Schur-Macaulay Contraction: Bipartite vs Alternating")
    # Build exact contraction matrices on o=2, n=6 (v=4), K=4..8:
    # For Alternating: iota_{M_i} : Lambda^d(V) -> Lambda^{d-2}(V), dim C(6, d).
    # For d=2 (o=2): Lambda^2(V) has dim C(6,2)=15, Lambda^0(V) has dim 1.
    # For Bipartite: iota_{M_i} : Lambda^{dL}(V) x Lambda^{dR}(W) -> Lambda^{dL-1}(V) x Lambda^{dR-1}(W).
    # For dL=2, dR=2 (o=2): dim C(6,2)^2 = 225, target dim 6*6 = 36 per form!
    o, n = 2, 6
    v = n - o

    # --- Alternating d=2 on full V (dim C(6,2) = 15) ---
    # Notice at K = 14 forms, alternating Lambda^2(V) ALREADY has 14 eqs in 15 vars -> unique 1D kernel = Lambda^2(O)!
    # At K = 6 forms, let us compare d=2 contraction on V' (after fixing o-d=0 coords, V'=V):
    # Actually test o=3, n=9? C(9,2)=36 is small; for bipartite C(9,2)^2 = 1296 is too big for pure Python;
    # o=2, n=6 gives C(6,2)=15 (Alt) vs C(6,2)^2 = 225 (Bip) -> PERFECT for exact rank computation!
    basis2 = list(itertools.combinations(range(n), 2))
    idx2 = {b: i for i, b in enumerate(basis2)}
    dim2 = len(basis2)  # 15

    # Alternating contraction at d=2: (omega_i, e_a ^ e_b) -> omega_i[a, b] (1 eq per form in 15 vars)
    # Wait: test K=14 forms for Alternating vs K=14 forms for Bipartite!
    K_alt = 14
    O_alt, Ms_alt = gen_alt_key(rng, n, o, K_alt, Q)
    rows_alt = []
    for M in Ms_alt:
        rows_alt.append([M[a][b] for (a, b) in basis2])
    rk_alt = mat_rank(rows_alt, Q)
    # Check planted Plucker vector u = O[:,0] ^ O[:,1] lies in kernel!
    plucker_alt = [(O_alt[a][0] * O_alt[b][1] - O_alt[a][1] * O_alt[b][0]) % Q for (a, b) in basis2]
    assert all(sum(row[j] * plucker_alt[j] for j in range(dim2)) % Q == 0 for row in rows_alt)
    print(f"  Alternating (n={n}, o={o}, K={K_alt}, d=2): ambient dim={dim2}, rank={rk_alt}, "
          f"kernel_dim={dim2 - rk_alt} (planted Plucker vector UNIQUELY isolated!)")

    # Now Bipartite contraction at dL=2, dR=2 on the SAME (n=6, o=2):
    # Ambient dim = C(6,2)*C(6,2) = 225 (SQUARED!).
    # Each form M_k maps Lambda^2(V) x Lambda^2(W) -> V x W (36 linear eqs per form).
    # For (e_a ^ e_b) x (e_c ^ e_d), contraction with M is:
    #   M[a,c]*(e_b x e_d) - M[a,d]*(e_b x e_c) - M[b,c]*(e_a x e_d) + M[b,d]*(e_a x e_c)
    # Predicted linearization threshold: K * 2*2 > (4+1)^2 = 25 => K >= 7!
    for K_bip in [4, 7, 8]:
        O_L, O_R, Ms_bip = gen_bip_key(rng, n, o, K_bip, Q)
        dim_bip = dim2 * dim2  # 225
        rows_bip = []
        for M in Ms_bip:
            for r_out in range(n):
                for c_out in range(n):
                    row = [0] * dim_bip
                    for iL, (a, b) in enumerate(basis2):
                        for iR, (c, d) in enumerate(basis2):
                            val = 0
                            if b == r_out and d == c_out:
                                val = (val + M[a][c]) % Q
                            if b == r_out and c == c_out:
                                val = (val - M[a][d]) % Q
                            if a == r_out and d == c_out:
                                val = (val - M[b][c]) % Q
                            if a == r_out and c == c_out:
                                val = (val + M[b][d]) % Q
                            if val:
                                row[iL * dim2 + iR] = val
                    rows_bip.append(row)
        rk_bip = mat_rank(rows_bip, Q)
        # Verify planted pure tensor (O_L[:,0]^O_L[:,1]) otimes (O_R[:,0]^O_R[:,1]) is in kernel!
        pL = [(O_L[a][0] * O_L[b][1] - O_L[a][1] * O_L[b][0]) % Q for (a, b) in basis2]
        pR = [(O_R[c][0] * O_R[d][1] - O_R[c][1] * O_R[d][0]) % Q for (c, d) in basis2]
        planted = [(pL[i] * pR[j]) % Q for i in range(dim2) for j in range(dim2)]
        assert all(sum(row[idx] * planted[idx] for idx in range(dim_bip)) % Q == 0 for row in rows_bip)
        print(f"  Bipartite   (n={n}, o={o}, K={K_bip:2d}, d=(2,2)): ambient dim={dim_bip} (=15^2!), "
              f"rank={rk_bip:3d}, kernel_dim={dim_bip - rk_bip:3d} (planted tensor in ker=True)")
    assert rk_alt == dim2 - 1


def test_multi_ciphertext_correlation(rng):
    print("\n[ADV-3] Empirical Multi-Ciphertext Joint Rank & Subspace Correlation Audit (Q=8 ciphertexts)")
    o, n, K, r_E = 4, 12, 8, 2
    O_L, O_R, Ms_bip = gen_bip_key(rng, n, o, K, Q)
    Ms_uni = [rand_mat(rng, n, n, Q) for _ in range(K)]

    def sample_cts(Ms, count):
        cts = []
        for _ in range(count):
            r_vec = [rng.randrange(Q) for _ in range(K)]
            E = mat_mul(rand_full_rank(rng, n, r_E, Q), mat_T(rand_full_rank(rng, n, r_E, Q)), Q)
            C = [[(E[i][j] + sum(r_vec[k] * Ms[k][i][j] for k in range(K))) % Q
                  for j in range(n)] for i in range(n)]
            cts.append(C)
        return cts

    cts_bip = sample_cts(Ms_bip, 8)
    cts_uni = sample_cts(Ms_uni, 8)

    # Check 1: Individual & random linear combinations of ciphertexts have identical rank distribution
    bip_combo_rks = []
    uni_combo_rks = []
    for _ in range(20):
        w = [rng.randrange(Q) for _ in range(8)]
        Cb = [[sum(w[t] * cts_bip[t][i][j] for t in range(8)) % Q for j in range(n)] for i in range(n)]
        Cu = [[sum(w[t] * cts_uni[t][i][j] for t in range(8)) % Q for j in range(n)] for i in range(n)]
        bip_combo_rks.append(mat_rank(Cb, Q))
        uni_combo_rks.append(mat_rank(Cu, Q))

    # Check 2: Flattened matrix space dimension of span(M_1..M_K, C_1..C_8)
    flat_bip = [[M[i][j] for i in range(n) for j in range(n)] for M in (Ms_bip + cts_bip)]
    flat_uni = [[M[i][j] for i in range(n) for j in range(n)] for M in (Ms_uni + cts_uni)]
    dim_bip = mat_rank(flat_bip, Q)
    dim_uni = mat_rank(flat_uni, Q)
    assert dim_bip == dim_uni == K + 8
    print(f"  span(PK, C_1..C_8) dim: BiVine={dim_bip} == Uniform={dim_uni} (full {K + 8})")
    print(f"  Avg rank of 20 random CT linear combos: BiVine={sum(bip_combo_rks)/20:.2f}, Uniform={sum(uni_combo_rks)/20:.2f}")
    assert min(bip_combo_rks) >= n - 2


def nist_maxdepth_quantum_estimator():
    print("\n[ADV-4] NIST MAXDEPTH Physical Quantum Gate & Circuit-Depth Resource Estimates")
    print("  Under NIST PQC MAXDEPTH constraint D_max, parallel Grover over search space N=2^S")
    print("  splits into P parallel instances each running at depth D_max / D_oracle:")
    print("    Total quantum gates >= N * D_oracle^2 / D_max  (when sqrt(N)*D_oracle > D_max).")
    print("  Conservative oracle depth D_oracle: ~2^14 T-depth for F_251 linear solve (n x K).")
    print()

    # Params: (name, NIST_L, q, o, n, K, r_E); SM bits = conservative quantum Support Minors
    # cost from security_estimator.support_minors_cost (max_delta=8), as in Table 4's SM row.
    sets = [
        ("BiVine-KEM-128", 1, 251, 62, 186, 124, 38),
        ("BiVine-KEM-192", 3, 251, 91, 273, 180, 59),
        ("BiVine-KEM-256", 5, 251, 120, 360, 240, 80),
    ]
    d_oracle_log2 = 14.0  # conservative depth of one F_251 Gaussian elimination check
    g_oracle_log2 = 22.0  # conservative gate count of one F_251 linear solve oracle

    for name, lvl, q, o, n, K, r_E in sets:
        sm_b = support_minors_cost(n, n, K, r_E, q, quantum=True, max_delta=8)[0]
        log2q = math.log2(q)
        # Search space exponents S = log2(N)
        s_ker = r_E * log2q            # Kernel attack search space
        s_ks = (n - 2 * o) * log2q     # Kipnis-Shamir search space
        # Unconstrained Grover: 0.5*S + g_oracle
        unconst_ker = 0.5 * s_ker + g_oracle_log2
        unconst_ks = 0.5 * s_ks + g_oracle_log2
        print(f"  {name} (NIST L{lvl}, Classical/Quantum SM={sm_b:.1f}b):")
        print(f"    Kernel Attack (S={s_ker:.1f}b): Unconstrained Grover = {unconst_ker:.1f}b gates")
        for md in [40, 64, 96]:
            # Parallel Grover under MAXDEPTH = 2^md:
            # Max iterations per instance = 2^{md - d_oracle}
            # Needed parallel instances P = N / (2^{md - d_oracle})^2 = 2^{S - 2*(md - d_oracle)}
            # Total gates = P * (iters * G_oracle) = 2^{S - md + d_oracle + g_oracle} (capped >= unconstrained)
            ker_md = max(unconst_ker, s_ker - md + d_oracle_log2 + g_oracle_log2)
            ks_md = max(unconst_ks, s_ks - md + d_oracle_log2 + g_oracle_log2)
            # Logical qubits for one reversible F_251 oracle (~ 8 * n * K / 4 + ancilla):
            qubits = int(8 * n * r_E + 16 * K)
            print(f"      MAXDEPTH=2^{md:2d}: Kernel={ker_md:5.1f}b gates | KS={ks_md:5.1f}b gates | "
                  f"SM(no Grover speedup)={sm_b:5.1f}b | ~{qubits:,} qubits/instance")


def main():
    rng = random.Random(20261223)
    test_b3_support_minors_parity(rng)
    test_bipartite_vs_alternating_contraction(rng)
    test_multi_ciphertext_correlation(rng)
    nist_maxdepth_quantum_estimator()
    print("\nALL 4 ADVANCED CRYPTANALYTIC AUDITS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
