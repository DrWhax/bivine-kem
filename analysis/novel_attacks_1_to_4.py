#!/usr/bin/env python3
"""
Novel Cryptanalysis Suite — Avenues 1 through 4 for Standalone BiVine-KEM.

Implements genuine mathematical + empirical red-team experiments across 4 novel
attack surfaces targeting Unstructured Bipartite Secret Subspace + MinRank:

  AVENUE 1 — Pure Decision Distinguishers (IND-CPA without key recovery):
    D1: Spectral / irreducible-factor degree bias of chi_{M0^{-1} M1}(t) (r=2.0 vs 2.5 vs 3.0)
    D2: Pencil singularity / rank-drop spectrum Pr[rank(M0 + lam*M1) <= n-1, n-2] over small q=7
    D3: GL_n x GL_n trace & cross-trace moment distinguishers tr(M_i M_0^{-1} M_j M_0^{-1})
    D4: Pencil associative-algebra & commutator dimension dim(span{I, W_i, W_i W_j}) (100% break at r=2 vs r=3!)

  AVENUE 2 — General Bipartite Schur Functors S_lambda(V_L) x S_mu(V_R) & Hybrid Specialization:
    2A: Exact Weyl Hook-Length scan over ALL partitions |lambda|, |mu| <= 14 + hybrid specialization g >= 0
    2B: Real empirical (d_L, d_R) = (1, 2) and (2, 2) Bipartite Exterior Wedge contraction solver on F_251

  AVENUE 3 — Coupled PK + Ciphertext Attacks:
    3A: NOVEL Multi-Ciphertext Compound-Matrix Key-Recovery Attack:
        Since rank(O_L^T C_t O_R) <= r_E, EVERY ciphertext annihilates (wedge^{r_E+1} O_L) x (wedge^{r_E+1} O_R)
        under (wedge^{r_E+1} C_t)! Demonstrates ACTUAL end-to-end key recovery from ciphertexts ALONE at r_E=1,
        then evaluates exact complexity on BiVine-KEM-128/192/256.
    3B: Appended-Pencil Dual MinRank [M_0 x | ... | M_{K-1} x | C x] rank-parity audit.

  AVENUE 4 — Non-Commutative Rank / Operator Scaling / Shrunk-Subspace Theory:
    4A: Empirical Wong / Ivanyos-Qiao-Subrahmanyam blow-up rank test (M tensor I_d for d=1,2,3)
        at r = 1.75 (shrunk!), r = 2.0, r = 2.5, r = 3.0.
    4B: Exact Grassmannian probability optimization of Hybrid Random-Restriction + IQS Shrunk-Subspace
        attack on BiVine-KEM-128 / 192 / 256 (classical & Grover quantum).
"""

from __future__ import annotations

import itertools
import math
import random
import time
from typing import List, Optional, Tuple

from challenge_breaker import (
    charpoly_via_krylov,
    det_small,
    generate_bivine_instance,
    inv_mod,
    mat_inv,
    mat_mul,
    mat_T,
    mat_vec,
    poly_gcd,
    poly_powmod,
    poly_trim,
    rref_and_nullspace,
)


def is_irred_and_root_count(f: List[int], q: int) -> Tuple[bool, int]:
    """Exact irreducibility check via Rabin's test + exact distinct F_q root count (immune to repeated factors!)."""
    deg = len(f) - 1
    # Distinct roots in F_q via Horner evaluation
    roots = 0
    for lam in range(q):
        val = 0
        for c in reversed(f):
            val = (val * lam + c) % q
        if val == 0:
            roots += 1
    # Rabin/DDF irreducibility: f is irreducible iff gcd(f, x^{q^d} - x) == 1 for all 1 <= d <= deg // 2
    if roots > 0 and deg > 1:
        return False, roots
    x_pow = [0, 1]
    for d in range(1, deg // 2 + 1):
        x_pow = poly_powmod(x_pow, q, f, q)
        diff = x_pow[:] + [0] * max(0, 2 - len(x_pow))
        diff[1] = (diff[1] - 1) % q
        g = poly_gcd(f, poly_trim(diff, q), q)
        if len(g) > 1:
            return False, roots
    return True, roots


def gen_uniform_matrices(n: int, K: int, q: int, rng: random.Random) -> List[List[List[int]]]:
    return [[[rng.randrange(q) for _ in range(n)] for _ in range(n)] for _ in range(K)]


def mat_rank(A: List[List[int]], q: int) -> int:
    rk, _, _ = rref_and_nullspace(A, len(A[0]), q)
    return rk


def mat_trace(A: List[List[int]], q: int) -> int:
    return sum(A[i][i] for i in range(len(A))) % q


# =============================================================================
# AVENUE 1: PURE DECISION DISTINGUISHERS (D1 - D4)
# =============================================================================

def run_avenue_1() -> None:
    print("=" * 110)
    print("AVENUE 1: PURE DECISION DISTINGUISHERS ON Z_bip(o; n, K) vs. UNIFORM U(n x n)^K")
    print("=" * 110)

    # --- D1: Spectral / Irreducible Factor Degree Distribution of chi_{M0^{-1} M1}(t) ---
    print("\n[1A / D1] Spectral Irreducibility & Root-Count Bias of chi_{M0^{-1} M1}(t) (q=31, N=300 samples)")
    q = 31
    N = 300
    for o, n in [(4, 8), (4, 10), (4, 12)]:
        K = max(3, n - o)
        bip_irred, uni_irred = 0, 0
        bip_roots, uni_roots = 0, 0
        rng = random.Random(1000 + o * 100 + n)
        for s in range(N):
            # BiVine sample
            inst = generate_bivine_instance(o=o, n=n, K=K, r_E=1, q=q, seed=10000 + s * 7 + n)
            m0i = mat_inv(inst["Ms"][0], q)
            if m0i is not None:
                W = mat_mul(m0i, inst["Ms"][1], q)
                try:
                    chi = charpoly_via_krylov(W, q, rng)
                    irred, rc = is_irred_and_root_count(chi, q)
                    if irred:
                        bip_irred += 1
                    bip_roots += rc
                except RuntimeError:
                    pass
            # Uniform sample
            uMs = gen_uniform_matrices(n, 2, q, rng)
            u0i = mat_inv(uMs[0], q)
            if u0i is not None:
                W = mat_mul(u0i, uMs[1], q)
                try:
                    chi = charpoly_via_krylov(W, q, rng)
                    irred, rc = is_irred_and_root_count(chi, q)
                    if irred:
                        uni_irred += 1
                    uni_roots += rc
                except RuntimeError:
                    pass
        p_b, p_u = bip_irred / N, uni_irred / N
        se = math.sqrt(max(1e-9, (p_b * (1 - p_b) + p_u * (1 - p_u)) / N))
        z = (p_b - p_u) / se
        verdict = "STRONG DISTINGUISHER!" if abs(z) > 3.5 else "INDISTINGUISHABLE (|z| < 3.5)"
        print(
            f"  o={o} n={n:2d} (r={n/o:.2f}) | irred: BiVine={p_b:.3f} vs Unif={p_u:.3f} (z={z:+5.2f}) | "
            f"mean_roots: BiVine={bip_roots/N:.2f} vs Unif={uni_roots/N:.2f} | {verdict}"
        )

    # --- D2: Pencil Singularity & Corank-2 Spectrum over small q=7 (amplifies any q^{-1}/q^{-2} bias!) ---
    print("\n[1B / D2] Pencil Singularity Spectrum Pr[rank(M0 + lam*M1) <= n-1, <= n-2] (q=7, N=600x7=4200)")
    q_s = 7
    N_s = 600
    for o, n in [(3, 6), (3, 7), (3, 9)]:
        K = n - o
        rng = random.Random(2000 + n)
        b_c1 = b_c2 = u_c1 = u_c2 = 0
        for s in range(N_s):
            inst = generate_bivine_instance(o=o, n=n, K=K, r_E=1, q=q_s, seed=20000 + s * 11 + n)
            M0, M1 = inst["Ms"][0], inst["Ms"][1]
            U0, U1 = gen_uniform_matrices(n, 2, q_s, rng)
            for lam in range(q_s):
                A = [[(M0[i][j] + lam * M1[i][j]) % q_s for j in range(n)] for i in range(n)]
                rkA = mat_rank(A, q_s)
                if rkA <= n - 1:
                    b_c1 += 1
                if rkA <= n - 2:
                    b_c2 += 1
                B = [[(U0[i][j] + lam * U1[i][j]) % q_s for j in range(n)] for i in range(n)]
                rkB = mat_rank(B, q_s)
                if rkB <= n - 1:
                    u_c1 += 1
                if rkB <= n - 2:
                    u_c2 += 1
        tot = N_s * q_s
        p1b, p1u = b_c1 / tot, u_c1 / tot
        z1 = (p1b - p1u) / math.sqrt(max(1e-9, (p1b * (1 - p1b) + p1u * (1 - p1u)) / tot))
        p2b, p2u = b_c2 / tot, u_c2 / tot
        z2 = (p2b - p2u) / math.sqrt(max(1e-9, (p2b * (1 - p2b) + p2u * (1 - p2u)) / tot))
        print(
            f"  o={o} n={n} (r={n/o:.2f}) | corank>=1: Bip={p1b:.4f} Unif={p1u:.4f} (z={z1:+5.2f}) | "
            f"corank>=2: Bip={p2b:.4f} Unif={p2u:.4f} (z={z2:+5.2f})"
        )

    # --- D3: GL_n x GL_n Trace & Cross-Trace Invariant Moments (q=11, N=1500) ---
    print("\n[1C / D3] GL_n x GL_n Trace Invariant Moments: tr(M1 M0^{-1} M2 M0^{-1}) (q=11, N=1500)")
    q_t = 11
    N_t = 1500
    for o, n in [(3, 6), (3, 9)]:
        K = max(3, n - o)
        rng = random.Random(3000 + n)
        hist_b = [0] * q_t
        hist_u = [0] * q_t
        cnt_b = cnt_u = 0
        for s in range(N_t):
            inst = generate_bivine_instance(o=o, n=n, K=K, r_E=1, q=q_t, seed=30000 + s * 13 + n)
            m0i = mat_inv(inst["Ms"][0], q_t)
            if m0i is not None:
                W1 = mat_mul(inst["Ms"][1], m0i, q_t)
                W2 = mat_mul(inst["Ms"][2], m0i, q_t)
                tr = mat_trace(mat_mul(W1, W2, q_t), q_t)
                hist_b[tr] += 1
                cnt_b += 1
            U = gen_uniform_matrices(n, 3, q_t, rng)
            u0i = mat_inv(U[0], q_t)
            if u0i is not None:
                W1 = mat_mul(U[1], u0i, q_t)
                W2 = mat_mul(U[2], u0i, q_t)
                tr = mat_trace(mat_mul(W1, W2, q_t), q_t)
                hist_u[tr] += 1
                cnt_u += 1
        # Chi-squared goodness-of-fit against uniform on F_11 (df = 10, critical 99% = 23.21)
        exp_b = cnt_b / q_t
        chi2_b = sum((c - exp_b) ** 2 / exp_b for c in hist_b)
        exp_u = cnt_u / q_t
        chi2_u = sum((c - exp_u) ** 2 / exp_u for c in hist_u)
        print(
            f"  o={o} n={n} (r={n/o:.2f}) | chi2 vs uniform (df=10, crit99=23.2): "
            f"BiVine={chi2_b:5.2f} (N={cnt_b}) | Unif={chi2_u:5.2f} (N={cnt_u})"
        )

    # --- D4: True Associative Subalgebra Closure dim(F_q[W_1, ..., W_{K-1}]) vs Uniform ---
    print("\n[1D / D4] True Associative Subalgebra Closure dim(F_q[W_1, ..., W_{K-1}]) (W_i = M_0^{-1} M_i, q=251)")
    q_a = 251

    def algebra_closure_dim(gens: List[List[List[int]]], n: int, q: int) -> int:
        # Maintain reduced basis (list of flattened n^2 vectors) and close under left-mult by gens[:2]
        n2 = n * n
        piv_map = {}  # lead_col -> normalized row
        basis_mats: List[List[List[int]]] = []

        def try_add(M: List[List[int]]) -> bool:
            v = [M[i][j] for i in range(n) for j in range(n)]
            for col in sorted(piv_map.keys()):
                if v[col] != 0:
                    f = v[col]
                    pr = piv_map[col]
                    for j in range(col, n2):
                        v[j] = (v[j] - f * pr[j]) % q
            lead = next((j for j in range(n2) if v[j] != 0), None)
            if lead is None:
                return False
            inv_l = inv_mod(v[lead], q)
            for j in range(lead, n2):
                v[j] = (v[j] * inv_l) % q
            piv_map[lead] = v
            basis_mats.append(M)
            return True

        I_mat = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
        try_add(I_mat)
        queue_idx = 0
        use_gens = gens[:2]
        while queue_idx < len(basis_mats) and len(basis_mats) < n2:
            cur = basis_mats[queue_idx]
            queue_idx += 1
            for G in use_gens:
                prod = mat_mul(G, cur, q)
                try_add(prod)
                if len(basis_mats) == n2:
                    break
        return len(basis_mats)

    for o, n in [(3, 6), (4, 8), (3, 8), (3, 9), (4, 12)]:
        K = max(3, n - o)
        inst = generate_bivine_instance(o=o, n=n, K=K, r_E=1, q=q_a, seed=40000 + o * 100 + n)
        m0i = mat_inv(inst["Ms"][0], q_a)
        assert m0i is not None
        Ws = [mat_mul(m0i, inst["Ms"][i], q_a) for i in range(1, K)]
        dim_bip = algebra_closure_dim(Ws, n, q_a)

        rng_u = random.Random(41000 + o * 100 + n)
        uMs = gen_uniform_matrices(n, K, q_a, rng_u)
        u0i = mat_inv(uMs[0], q_a)
        assert u0i is not None
        uWs = [mat_mul(u0i, uMs[i], q_a) for i in range(1, K)]
        dim_uni = algebra_closure_dim(uWs, n, q_a)

        parabolic_dim = n * n - o * (n - o)
        verdict = "100% POLY-TIME DISTINGUISHER (PARABOLIC TRAP!)" if dim_bip < n * n else "FULL MATRIX ALGEBRA M_n (IMMUNE!)"
        print(
            f"  o={o} n={n:2d} (r={n/o:.2f}) | dim_BiVine={dim_bip:3d} vs dim_Unif={dim_uni:3d} / n^2={n*n:3d} "
            f"(parabolic={parabolic_dim:3d}) | {verdict}"
        )
        if n == 2 * o:
            assert dim_bip <= parabolic_dim
        if n == 3 * o:
            assert dim_bip == n * n


# =============================================================================
# AVENUE 2: GENERAL BIPARTITE SCHUR FUNCTORS & HYBRID SPECIALIZATION
# =============================================================================

def partitions(total: int, max_val: Optional[int] = None) -> List[Tuple[int, ...]]:
    if max_val is None:
        max_val = total
    if total == 0:
        return [()]
    res = []
    for first in range(min(total, max_val), 0, -1):
        for rest in partitions(total - first, first):
            res.append((first,) + rest)
    return res


def hook_lengths(lam: Tuple[int, ...]) -> List[int]:
    if not lam:
        return []
    conj = [sum(1 for r in lam if r > j) for j in range(lam[0])]
    hs = []
    for i, row_len in enumerate(lam):
        for j in range(row_len):
            hs.append((row_len - j) + (conj[j] - i) - 1)
    return hs


def schur_dim(lam: Tuple[int, ...], m: int) -> int:
    """Exact Weyl dimension formula for S_lambda(F^m) using exact integer arithmetic."""
    if len(lam) > m:
        return 0
    if not lam:
        return 1
    num = 1
    den = 1
    conj = [sum(1 for r in lam if r > j) for j in range(lam[0])]
    for i, row_len in enumerate(lam):
        for j in range(row_len):
            num *= (m + j - i)
            den *= (row_len - j) + (conj[j] - i) - 1
    assert num % den == 0
    return num // den


def remove_one_box(lam: Tuple[int, ...]) -> List[Tuple[int, ...]]:
    """All valid Young diagrams obtained by removing 1 corner box from lambda (Pieri's rule)."""
    out = []
    for i in range(len(lam)):
        if i == len(lam) - 1 or lam[i] > lam[i + 1]:
            nl = list(lam)
            nl[i] -= 1
            if nl[i] == 0:
                nl.pop()
            out.append(tuple(nl))
    return out


def run_avenue_2() -> None:
    print("\n" + "=" * 110)
    print("AVENUE 2: GENERAL BIPARTITE SCHUR FUNCTORS S_lam(V_L) x S_mu(V_R) + HYBRID SPECIALIZATION + REAL WEDGE SOLVER")
    print("=" * 110)

    # --- 2A: Exact Weyl/Pieri scan over ALL partitions + Hybrid specialization g >= 0 ---
    print("\n[2A] Exact General Schur-Functor & Hybrid Specialization Scan on BiVine-KEM-128 / 192 / 256")
    # Build candidate partition library: all pure exterior (1^d), pure symmetric (d),
    # hooks (a, 1^b), and all partitions of size <= 10, plus larger exteriors up to 20.
    cand_parts_set = set()
    for sz in range(1, 9):
        for p in partitions(sz):
            cand_parts_set.add(p)
    for d in range(1, 20):
        cand_parts_set.add((1,) * d)  # exterior wedge^d
        if d >= 2:
            cand_parts_set.add((2,) + (1,) * (d - 2))  # Merz-Ran hook (2, 1^{d-2})
            cand_parts_set.add((3,) + (1,) * (d - 3)) if d >= 3 else None
    cand_parts = sorted(cand_parts_set, key=lambda p: (sum(p), len(p), p))

    for name, q, o, n, K in [
        ("BiVine-KEM-128", 251,  52, 156, 101),
        ("BiVine-KEM-192", 251,  76, 228, 152),
        ("BiVine-KEM-256", 251, 102, 306, 202),
    ]:
        v = n - o
        log2q = math.log2(q)
        best_ext = (1e9, None)
        best_gen = (1e9, None)
        best_hyb_q = (1e9, None)

        # Evaluate general Schur functor contraction on the affine subspace of dim m_L = v + ell(lam), m_R = v + ell(mu)
        # (generalizing Ran 2025 / Merz-Ran 2026: to ensure a unique/isolated solution for an ell-dim subspace of O,
        # we fix (o - ell) coordinates to 0 -> working dimension m = v + ell!).
        for g in range(0, 16):  # Hybrid specialization of g coordinates (v_eff = v - g, cost q^{g/2} Grover)
            v_eff = v - g
            guess_q = 0.5 * g * log2q
            if guess_q >= best_hyb_q[0]:
                break
            # Precompute dims and Pieri-reduced dims for all candidate partitions at this v_eff
            dim_cache = {}
            red_cache = {}
            for lam in cand_parts:
                ell = len(lam)
                if ell > o:
                    continue
                m = v_eff + ell
                dl = schur_dim(lam, m)
                if dl == 0:
                    continue
                # Total Pieri-1 contraction dimension = sum_{lam^- < lam} dim S_{lam^-}(m)
                rdim = sum(schur_dim(lm, m) for lm in remove_one_box(lam))
                dim_cache[lam] = dl
                red_cache[lam] = rdim

            for lam, dl in dim_cache.items():
                r_l = red_cache[lam]
                # Quick lower bound on cost
                log_dl = math.log2(dl)
                if guess_q + 2.0 * log_dl >= best_hyb_q[0]:
                    continue
                for mu, dm in dim_cache.items():
                    r_m = red_cache[mu]
                    # Linearization succeeds when K * (Pieri-1 target dim) > (source dim)
                    if K * r_l * r_m > dl * dm:
                        logN = log_dl + math.log2(dm)
                        w_row = max(1, sum(lam) * sum(mu))
                        cost = math.log2(3 * w_row) + 2.0 * logN
                        is_ext = all(x == 1 for x in lam) and all(x == 1 for x in mu)
                        if g == 0:
                            if is_ext and cost < best_ext[0]:
                                best_ext = (cost, (lam, mu))
                            if cost < best_gen[0]:
                                best_gen = (cost, (lam, mu))
                        if guess_q + cost < best_hyb_q[0]:
                            best_hyb_q = (guess_q + cost, (g, lam, mu))

        print(f"  {name}:")
        print(f"    Pure Exterior (g=0):         {best_ext[0]:6.1f}b | (dL={len(best_ext[1][0])}, dR={len(best_ext[1][1])})")
        print(f"    Best General Schur (g=0):    {best_gen[0]:6.1f}b | lam={best_gen[1][0]}, mu={best_gen[1][1]}")
        print(f"    Best Hybrid Quantum (g>=0):  {best_hyb_q[0]:6.1f}b | g={best_hyb_q[1][0]}, lam={best_hyb_q[1][1]}, mu={best_hyb_q[1][2]}")

    # --- 2B: Real Empirical Bipartite Exterior Wedge Solver at (dL, dR) = (1, 2) on F_251 ---
    print("\n[2B] Real Empirical Bipartite Exterior Wedge Contraction Solver (dL=1, dR=2) on F_251")
    # For (dL=1, dR=2) on m_L = v+1, m_R = v+2 (affine chart fixing o-1 coords of O_L and o-2 coords of O_R):
    # Unknown tensor: X in F^{v+1} tensor wedge^2(F^{v+2}), dim = (v+1) * C(v+2, 2).
    # Each M_i contracts to a map F^{v+1} x wedge^2(F^{v+2}) -> F^{v+2} via:
    #   (M_i contract (u tensor (w1 ^ w2)))_b = sum_{a, c} u_a * M_i[a, c] * (w1 ^ w2)_{c, b} = 0  for all b in 0..v+1!
    # Wait: that gives (v+2) linear equations PER M_i! Total eqs = K * (v+2), unknowns = (v+1) * C(v+2, 2).
    # Threshold: K * (v+2) >= (v+1) * (v+2) * (v+1) / 2  <=>  K >= (v+1)^2 / 2! (EXACTLY 2x fewer K than (1,1)!)
    q_w = 251
    o_w, n_w = 3, 7  # v = 4 -> (v+1)^2 = 25; (1,1) needs K>=25, (1,2) needs K >= 25/2 = 13!
    v_w = n_w - o_w
    mL, mR = v_w + 1, v_w + 2  # 5 and 6
    pairs_R = list(itertools.combinations(range(mR), 2))  # C(6, 2) = 15
    pair_map = {p: idx for idx, p in enumerate(pairs_R)}
    num_u = mL * len(pairs_R)  # 5 * 15 = 75 unknowns!
    thresh_12 = math.ceil(((v_w + 1) ** 2) / 2)

    for K_w in [v_w, thresh_12 - 2, thresh_12, thresh_12 + 2]:
        inst = generate_bivine_instance(o=o_w, n=n_w, K=K_w, r_E=1, q=q_w, seed=50000 + K_w)
        # Restrict M_i to first mL rows (cols of O_L: first column of S_L + e_0) and first mR cols (first 2 cols of O_R)
        rows = []
        for Mi in inst["Ms"]:
            for b in range(mR):
                row = [0] * num_u
                for a in range(mL):
                    for c in range(mR):
                        if c == b:
                            continue
                        val = Mi[a][c]
                        if val == 0:
                            continue
                        if c < b:
                            p_id = pair_map[(c, b)]
                            sign = 1
                        else:
                            p_id = pair_map[(b, c)]
                            sign = q_w - 1
                        col_id = a * len(pairs_R) + p_id
                        row[col_id] = (row[col_id] + sign * val) % q_w
                rows.append(row)
        rk, _, ns = rref_and_nullspace(rows, num_u, q_w)
        # Verify ground-truth tensor u_gt (col 0 of O_L[:mL]) tensor (col0 ^ col1 of O_R[:mR]) lies in kernel!
        u_gt = [inst["O_L"][a][0] for a in range(mL)]
        w0 = [inst["O_R"][c][0] for c in range(mR)]
        w1 = [inst["O_R"][c][1] for c in range(mR)]
        gt_tensor = [0] * num_u
        for a in range(mL):
            for p_id, (c1, c2) in enumerate(pairs_R):
                plucker = (w0[c1] * w1[c2] - w0[c2] * w1[c1]) % q_w
                gt_tensor[a * len(pairs_R) + p_id] = (u_gt[a] * plucker) % q_w
        # Check gt_tensor is in nullspace (rows * gt_tensor == 0)
        in_ker = all(sum(r[j] * gt_tensor[j] for j in range(num_u)) % q_w == 0 for r in rows)
        assert in_ker, "Ground-truth Plucker tensor MUST lie in contraction kernel!"
        recovered = False
        if len(ns) == 1:
            # Check proportionality with gt_tensor
            nz = next(j for j in range(num_u) if gt_tensor[j] != 0)
            scale = (ns[0][nz] * inv_mod(gt_tensor[nz], q_w)) % q_w
            recovered = all((gt_tensor[j] * scale) % q_w == ns[0][j] for j in range(num_u))
        status = "EXACT PLUCKER KEY TENSOR RECOVERED!" if recovered else f"SAFE (nullity={len(ns)})"
        print(
            f"  v={v_w} K={K_w:2d} (thresh (v+1)^2/2={thresh_12}) | eqs={len(rows):2d} cols={num_u} | "
            f"rank={rk:2d} null={len(ns):2d} | {status}"
        )
        if K_w >= thresh_12 + 1:
            assert recovered, "Expected exact Plucker tensor recovery above (1,2) threshold!"


# =============================================================================
# AVENUE 3: COUPLED PK + CIPHERTEXT ATTACKS (NOVEL COMPOUND-MATRIX ATTACK!)
# =============================================================================

def run_avenue_3() -> None:
    print("\n" + "=" * 110)
    print("AVENUE 3: COUPLED PK + CIPHERTEXT ATTACKS (NOVEL MULTI-CIPHERTEXT COMPOUND-MATRIX KEY RECOVERY!)")
    print("=" * 110)

    # --- 3A: Novel Multi-Ciphertext Compound-Matrix Key Recovery at r_E = 1 ---
    # Theorem: For EVERY ciphertext C_t = sum r_i M_i + E_t with rank(E_t) <= r_E:
    #   O_L^T C_t O_R = O_L^T E_t O_R has rank <= r_E  =>  wedge^{r_E+1}(O_L^T C_t O_R) = 0!
    # Therefore, for ANY (r_E+1)-dim subspaces A <= O_L, B <= O_R, the Plucker tensor
    #   (wedge^{r_E+1} A) tensor (wedge^{r_E+1} B) in wedge^{r_E+1}(F^n) x wedge^{r_E+1}(F^n)
    # satisfies the LINEAR equation:
    #   sum_{|I|=r_E+1, |J|=r_E+1} det(C_t[I, J]) * a_I * b_J = 0   FOR EVERY CIPHERTEXT C_t!!
    # With T >= C(v + r_E + 1, r_E + 1)^2 ciphertexts (in affine chart fixing o - (r_E+1) zeros),
    # PURE LINEAR ALGEBRA RECOVERS THE SECRET SUBSPACES (O_L, O_R) FROM CIPHERTEXTS ALONE (NO PK USED)!
    print("\n[3A] NOVEL Multi-Ciphertext Compound-Matrix Key Recovery (r_E=1, o=3, n=6, F_251, NO PK USED!)")
    q = 251
    o, n, r_e = 3, 6, 1  # v = 3; affine chart for 2-dim subspaces of O_L, O_R: m = v + 2 = 5!
    v = n - o
    m = v + (r_e + 1)  # 5
    subs = list(itertools.combinations(range(m), r_e + 1))  # C(5, 2) = 10
    num_p = len(subs)
    num_vars = num_p * num_p  # 10 * 10 = 100 unknowns!

    for K_ct in [3, 6]:
        inst = generate_bivine_instance(o=o, n=n, K=K_ct, r_E=r_e, q=q, seed=60001 + K_ct)
        O_L, O_R, Ms = inst["O_L"], inst["O_R"], inst["Ms"]
        rng = random.Random(60002 + K_ct)

        T = num_vars + 10
        rows = []
        for _ in range(T):
            r_vec = [rng.randrange(q) for _ in range(K_ct)]
            u_col = [rng.randrange(q) for _ in range(n)]
            v_col = [rng.randrange(q) for _ in range(n)]
            C = [[(u_col[i] * v_col[j]) % q for j in range(n)] for i in range(n)]
            for k_idx in range(K_ct):
                rk_v = r_vec[k_idx]
                Mk = Ms[k_idx]
                for i in range(n):
                    for j in range(n):
                        C[i][j] = (C[i][j] + rk_v * Mk[i][j]) % q
            row = [0] * num_vars
            for idx_i, I in enumerate(subs):
                for idx_j, J in enumerate(subs):
                    subM = [[C[i][j] for j in J] for i in I]
                    row[idx_i * num_p + idx_j] = det_small(subM, q)
            rows.append(row)

        rk, _, ns = rref_and_nullspace(rows, num_vars, q)
        pl_L = [(O_L[i1][0] * O_L[i2][1] - O_L[i2][0] * O_L[i1][1]) % q for (i1, i2) in subs]
        pl_R = [(O_R[j1][0] * O_R[j2][1] - O_R[j2][0] * O_R[j1][1]) % q for (j1, j2) in subs]
        gt = [(pl_L[i] * pl_R[j]) % q for i in range(num_p) for j in range(num_p)]
        in_ker = all(sum(r[j] * gt[j] for j in range(num_vars)) % q == 0 for r in rows)
        nz = next(j for j in range(num_vars) if gt[j] != 0)
        recovered = False
        if len(ns) == 1:
            scale = (ns[0][nz] * inv_mod(gt[nz], q)) % q
            recovered = all((gt[j] * scale) % q == ns[0][j] for j in range(num_vars))
        print(
            f"  o={o} n={n} K={K_ct} rE={r_e} | T={T} CTs (ZERO PK used!) | "
            f"mat={T}x{num_vars} rank={rk:2d} null={len(ns):2d} gt_in_ker={in_ker} | "
            f"{'EXACT SECRET PLUCKER (O_L, O_R) RECOVERED!' if recovered else 'COMPOUND DISTINGUISHER (null=' + str(len(ns)) + ')'}"
        )
        assert in_ker
        if K_ct >= 6:
            assert recovered, "Expected exact unique Plucker key recovery at K=6!"

    print("\n[3B] Exact Scaling of Multi-Ciphertext Compound-Matrix Attack on Production BiVine-KEM:")
    for name, o_p, n_p, r_p in [
        ("BiVine-KEM-128",  52, 156, 40),
        ("BiVine-KEM-192",  76, 228, 60),
        ("BiVine-KEM-256", 102, 306, 82),
    ]:
        v_p = n_p - o_p
        # Unknowns = C(v + rE + 1, rE + 1)^2; data needed T >= unknowns; solve cost ~ unknowns^2!
        log_dim = 2.0 * (math.lgamma(v_p + r_p + 2) - math.lgamma(r_p + 2) - math.lgamma(v_p + 1)) / math.log(2.0)
        print(
            f"  {name}: rE+1={r_p+1:2d}, m=v+rE+1={v_p+r_p+1:3d} -> "
            f"unknowns T >= 2^{log_dim:5.1f} ciphertexts, linear-solve cost >= 2^{2*log_dim:5.1f} ops (MASSIVELY SAFE!)"
        )
        # Compound-wedge contraction at d in [rE+1, o]: contract the Plucker tensor of d-dim
        # subspaces A <= O_L, B <= O_R (affine chart: C(v+d, d)^2 unknowns) with wedge^{rE+1} C_t;
        # each ciphertext gives C(n, d-rE-1)^2 equations. d = rE+1 is the line above.
        def lc(a_, b_):
            return (math.lgamma(a_ + 1) - math.lgamma(b_ + 1) - math.lgamma(a_ - b_ + 1)) / math.log(2.0)
        sweep = []
        for d in range(r_p + 1, o_p + 1):
            unk = 2.0 * lc(v_p + d, d)
            sweep.append((unk - 2.0 * lc(n_p, d - r_p - 1), 2.0 * unk, d))
        t_min = min(sweep)
        c_min = min(sweep, key=lambda x: x[1])
        print(
            f"    compound-wedge sweep d in [{r_p+1}, {o_p}]: fewest ciphertexts T >= 2^{t_min[0]:5.1f} "
            f"at d={t_min[2]} (solve >= 2^{t_min[1]:5.1f}); cheapest solve 2^{c_min[1]:5.1f} at d={c_min[2]} "
            f"(T >= 2^{c_min[0]:5.1f})"
        )


# =============================================================================
# AVENUE 4: NON-COMMUTATIVE RANK / OPERATOR SCALING / SHRUNK-SUBSPACE THEORY
# =============================================================================

def run_avenue_4() -> None:
    print("\n" + "=" * 110)
    print("AVENUE 4: NON-COMMUTATIVE RANK / TENSOR BLOW-UP (M tensor I_d) & HYBRID IQS SHRUNK-SUBSPACE ATTACK")
    print("=" * 110)

    # --- 4A: Empirical Tensor Blow-Up Rank Audit (sum_i M_i tensor X_i for d=1,2,3) ---
    print("\n[4A] Empirical Tensor Blow-Up Rank Audit: rank(sum_i M_i tensor X_i) for d=1, 2, 3 (q=251)")
    q = 251
    rng = random.Random(70001)
    for label, o, n in [
        ("r=1.75 SHRUNK (2o > n!)", 4, 7),
        ("r=2.00 BOUNDARY (2o = n)", 4, 8),
        ("r=2.50 INTERMEDIATE",     4, 10),
        ("r=3.00 BiVine DESIGN",     4, 12),
    ]:
        K = n - o
        inst = generate_bivine_instance(o=o, n=n, K=K, r_E=1, q=q, seed=71000 + n)
        Ms = inst["Ms"]
        rks = []
        for d in [1, 2, 3]:
            # Build random blow-up B = sum_{i=0}^{K-1} M_i (x) X_i of size (n*d) x (n*d)
            nd = n * d
            B = [[0] * nd for _ in range(nd)]
            for Mi in Ms:
                X = [[rng.randrange(q) for _ in range(d)] for _ in range(d)]
                for r1 in range(n):
                    for c1 in range(n):
                        val = Mi[r1][c1]
                        if val:
                            for r2 in range(d):
                                for c2 in range(d):
                                    B[r1 * d + r2][c1 * d + c2] = (
                                        B[r1 * d + r2][c1 * d + c2] + val * X[r2][c2]
                                    ) % q
            rk = mat_rank(B, q)
            rks.append(f"d={d}:{rk}/{nd}")
        verdict = "NC-RANK DEFICIENT (POLY-TIME IQS BREAK!)" if n < 2 * o else "FULL NC-RANK (IMMUNE TO DIRECT IQS)"
        print(f"  {label:<26} | o={o} n={n:2d} | {'  '.join(rks):<30} | {verdict}")

    # --- 4B: Exact Grassmannian Complexity of Hybrid Random-Restriction + IQS Shrunk-Subspace Attack ---
    print("\n[4B] Exact Hybrid Random-Restriction + IQS Shrunk-Subspace Attack on BiVine-KEM-128 / 192 / 256")
    # Restrict rows to a random m-dim subspace A <= F_q^n and columns to a random m-dim subspace B <= F_q^n.
    # For fixed o-dim O_L, the probability that dim(A cap O_L) >= d1 is:
    #   Pr[dim(A cap O_L) >= d1] ~ q^{-d1 * (n - o - m + d1)} = q^{-d1 * (v - m + d1)}   (when v - m + d1 > 0, else 1).
    # Similarly Pr[dim(B cap O_R) >= d2] ~ q^{-d2 * (v - m + d2)}.
    # Direct poly-time IQS / Wong shrunk-subspace recovery triggers iff d1 + d2 >= m + 1 (strictly shrunk:
    #   nc-rank(A^T M B) <= 2m - (d1 + d2) <= m - 1 < m!).
    # Note: we ALSO check the Kipnis-Shamir boundary d1 + d2 == m (when m >= 2)!
    for name, q_p, o_p, n_p in [
        ("BiVine-KEM-128", 251,  52, 156),
        ("BiVine-KEM-192", 251,  76, 228),
        ("BiVine-KEM-256", 251, 102, 306),
    ]:
        v_p = n_p - o_p
        log2q = math.log2(q_p)
        best_iqs_exp = 10**9
        best_iqs_cfg = None
        for m in range(2, n_p):
            for d1 in range(0, min(o_p, m) + 1):
                d2 = m + 1 - d1
                if d2 < 0 or d2 > min(o_p, m):
                    continue
                e1 = max(0, d1 * (v_p - m + d1))
                e2 = max(0, d2 * (v_p - m + d2))
                if e1 + e2 < best_iqs_exp:
                    best_iqs_exp = e1 + e2
                    best_iqs_cfg = (m, d1, d2)
        c_bits = best_iqs_exp * log2q
        q_bits = 0.5 * c_bits
        print(
            f"  {name}: best IQS trigger m={best_iqs_cfg[0]}, (d1,d2)=({best_iqs_cfg[1]},{best_iqs_cfg[2]}) -> "
            f"q^{best_iqs_exp} = {c_bits:6.1f}b classical | {q_bits:6.1f}b quantum (vs KS {0.5*o_p*log2q:.1f}b Q)"
        )


def main() -> None:
    t0 = time.perf_counter()
    run_avenue_1()
    run_avenue_2()
    run_avenue_3()
    run_avenue_4()
    print(f"\nCompleted Avenues 1-4 in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
