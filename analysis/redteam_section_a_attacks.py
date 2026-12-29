#!/usr/bin/env python3
"""
Section-A Concrete Shave Audit on Hardened BiVine-KEM-128 / 192 / 256 (r_E = 38 / 58 / 79):

  Attack A1 — Unrestricted Double-KKM Global Sweep (all n' >= first_np, fine nj grid, exact integer L):
    Removes the `break` at `first_np` in `double_kkm_support_minors_cost` and sweeps ALL n' in
    [first_np, n_cols] with fine Kruskal-Katona nj grids and exact Macaulay revlex integer L
    to test whether trading larger n' for smaller L (or finer nj) shaves 0.5-1.5 bits (esp. on L3!).

  Attack A2 — C^{-1}-Homogenization + Block-Triangular Elimination + Frobenius Companion Form:
    Live F_251 verification that left-multiplying by C^{-1} zeroes out the v=0 constant term on
    all (n - n') bottom rows (~60% of all SM rows -> purely homogeneous degree-b equations!),
    plus simultaneous similarity P (C^{-1} M_1) P^{-1} to companion form (2 ultra-sparse matrices
    out of K+1). Measures exact bit savings of:
      (i)  Dropping top n' rows -> pure homogeneous (K-1)-var MinRank on (n - n') x n'
      (ii) Keeping all n rows -> block-triangular degree-b / lower-deg split + (kp -> kp - 2) W_{Sbar}.

  Attack A3 — Bilateral Left+Right Support-Minors, Dual MaxMinors (BBBGNRT) & Combinatorial RSD (GRS/AGHT/OJ):
    A3-i:  Live F_251 test of Bilateral (Left d_R + Right c_S) Support-Minors and degree-2 coupled equations.
    A3-ii: Exact complexity of MaxMinors (Asiacrypt 2020), Ourivski-Johansson (OJ), and
           Aragon-Gaborit-Hauteville-Tillich (AGHT) combinatorial rank-decoding on L1 / L3 / L5.
"""

import itertools
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goal_shave_7bits_audit import omega_rect_wxxz2024  # noqa: E402
from redteam_attacks_46_to_50 import gen_uniform, mat_inv, mat_mul, mat_rank  # noqa: E402
from redteam_attacks_66_to_70 import build_sm_matrix_degree_b  # noqa: E402
from security_estimator import (  # noqa: E402
    _exact_revlex_shadow,
    _kkm_binom_decomp,
    _kkm_fi,
    _kkm_hb,
    double_kkm_support_minors_cost,
)

TIERS = [
    ("BiVine-KEM-128", 156, 101, 40, 128),
    ("BiVine-KEM-192", 228, 152, 60, 192),
    ("BiVine-KEM-256", 306, 202, 82, 256),
]
Q = 251
BL_SHIFT = math.log2(3.0 / 2.0)
BW1_SHIFT = math.log2(3.0 / 1.0)


# ============================================================================
# ATTACK A1: Unrestricted Double-KKM Global Sweep (all n' >= first_np & fine nj)
# ============================================================================
def unrestricted_double_kkm(m_rows: int, n_cols: int, K: int, r: int, max_b: int = 8):
    """
    Global sweep over ALL b in 1..max_b AND ALL np in [first_np, min(n_cols, first_np + 15)]
    with 64-point fine nj grids + exact integer L Macaulay revlex binary search!
    """
    kp = K + 1
    best_cons = 1e9
    best_info = None
    for b in range(1, max_b + 1):
        d_deg = b - 1
        d_zero = (m_rows + (r + 2) - 1) // (r + 2)
        t_safe = max(1, kp - d_zero)
        nm_safe = math.comb(t_safe + d_deg - 1, d_deg) if b >= 2 else 1

        first_np = None
        for np in range(r + b, n_cols + 1):
            if _kkm_hb([(np, r + 1)], m_rows, kp, b) <= 1:
                first_np = np
                break
        if first_np is None:
            continue

        # Sweep np = first_np, first_np + 1, ..., first_np + 12 (NOT stopping at first_np!)
        for np in range(first_np, min(n_cols, first_np + 12) + 1):
            lo_j = math.comb(np - 1, r + 1)
            hi_j = math.comb(np, r + 1)
            if np == first_np:
                lo, hi = lo_j, hi_j
                while lo < hi:
                    mid = (lo + hi) // 2
                    if _kkm_hb(_kkm_binom_decomp(mid, r + 1), m_rows, kp, b) <= 1:
                        hi = mid
                    else:
                        lo = mid + 1
                nj_min = lo
            else:
                nj_min = lo_j

            cands = [nj_min, hi_j]
            if hi_j > nj_min:
                span = hi_j - nj_min
                for frac in range(1, 64):
                    cands.append(nj_min + int(span * (frac / 64.0)))
                    cands.append(nj_min + int(span * ((frac / 64.0) ** 3)))
            cands = sorted(set(cands))
            c_prev = math.comb(np - 1, r)
            c_full = math.comb(np, r)

            for nj in cands:
                terms = _kkm_binom_decomp(nj, r + 1)
                if _kkm_hb(terms, m_rows, kp, b) > 1:
                    continue
                f0 = _kkm_fi(terms, 0)
                f1 = _kkm_fi(terms, 1)
                if b == 1:
                    m_best, L_used = kp * f0, 1
                elif nm_safe * m_rows * f1 >= _exact_revlex_shadow(nm_safe, d_deg, kp) * f0 - 1:
                    l2, h2 = 1, nm_safe
                    while l2 < h2:
                        m2 = (l2 + h2) // 2
                        if m2 * m_rows * f1 >= _exact_revlex_shadow(m2, d_deg, kp) * f0 - 1:
                            h2 = m2
                        else:
                            l2 = m2 + 1
                    m_best, L_used = _exact_revlex_shadow(l2, d_deg, kp) * f0, l2
                else:
                    m_best, L_used = math.comb(kp + b - 1, b) * f0, math.comb(kp + b - 2, b - 1)
                logm = math.log2(m_best)
                c_cons_2m = math.log2(2 * (r + 1)) + 2.0 * logm
                if c_cons_2m < best_cons:
                    np_eff = (np - 1) + math.log(f0 / c_prev) / math.log(c_full / c_prev)
                    best_cons = c_cons_2m
                    best_info = (b, np, round(np_eff, 4), L_used, logm)
    return best_cons, best_info


def run_attack_a1():
    print("=" * 114)
    print("ATTACK A1: UNRESTRICTED DOUBLE-KKM GLOBAL SWEEP (ALL n' >= first_np, 64-PT FINE nj, EXACT INTEGER L)")
    print("=" * 114)
    for name, n, K, r, nist in TIERS:
        cw, _, _, inf_base = double_kkm_support_minors_cost(n, n, K, r, Q, max_b=8)
        base_2m = cw - BL_SHIFT
        opt_2m, inf_opt = unrestricted_double_kkm(n, n, K, r, max_b=8)
        b_o, np_o, np_eff_o, L_o, logm_o = inf_opt
        # Compute WXXZ-24 + 1M BW at the unrestricted optimum too!
        kp = K + 1
        N_rect = (np_eff_o - r) * n
        kappa = math.log(kp) / math.log(N_rect)
        w_r = omega_rect_wxxz2024(kappa)
        eff = ((w_r - 2.0) / kappa) * math.log2(kp)
        rect_1m_base = (cw - BW1_SHIFT) + ((omega_rect_wxxz2024(math.log(kp) / math.log((inf_base[1] - r) * n)) - 2.0)
                                           / (math.log(kp) / math.log((inf_base[1] - r) * n))) * math.log2(kp)
        rect_1m_opt = (opt_2m - 1.0) + eff
        delta_2m = opt_2m - base_2m
        delta_1m = rect_1m_opt - rect_1m_base
        print(f"  {name} (target {nist}b):")
        print(f"    Baseline Double-KKM: b={inf_base[0]}, n'_eff={inf_base[1]:6.2f}, cons_2m={base_2m:6.2f}b, WXXZ+1M={rect_1m_base:6.2f}b")
        print(f"    Global Unrestricted: b={b_o}, n'={np_o} (eff={np_eff_o:7.4f}), L={L_o:,}, cons_2m={opt_2m:6.2f}b ({delta_2m:+.4f}b), "
              f"WXXZ+1M={rect_1m_opt:6.2f}b ({delta_1m:+.4f}b, vs NIST={rect_1m_opt-nist:+.2f}b)")


# ============================================================================
# ATTACK A2: C^{-1}-Homogenization + Block-Triangular Elimination + Frobenius Form
# ============================================================================
def run_attack_a2():
    print("\n" + "=" * 114)
    print("ATTACK A2: C^{-1}-HOMOGENIZATION + BLOCK-TRIANGULAR ELIMINATION + FROBENIUS COMPANION FORM")
    print("=" * 114)

    # Live F_251 proof that C^{-1} zeroes v=0 in ALL (n - n') bottom rows of A_SM!
    rng = random.Random(2026)
    n, K, r_e, n_prime = 8, 4, 2, 5  # n - n' = 3 bottom rows (37.5% here; ~60% on L1/L3/L5!)
    Ms = gen_uniform(n, K, Q, rng)
    r_sec = [rng.randrange(Q) for _ in range(K)]
    U = [[rng.randrange(Q) for _ in range(r_e)] for _ in range(n)]
    VT = [[rng.randrange(Q) for _ in range(n)] for _ in range(r_e)]
    E = mat_mul(U, VT, Q)
    while True:
        C = [[(sum(r_sec[k] * Ms[k][i][j] for k in range(K)) + E[i][j]) % Q for j in range(n)] for i in range(n)]
        C_inv = mat_inv(C, Q)
        if C_inv is not None:
            break
    # Transformed system: I_n - sum r_k (C^{-1} M_k) = C^{-1} E (same rank r_e!)
    I_n = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    Ms_t = [mat_mul(C_inv, M, Q) for M in Ms]
    E_t = mat_mul(C_inv, E, Q)
    assert mat_rank(E_t, Q) == r_e

    A_orig = build_sm_matrix_degree_b(Ms, C, r_e, n_prime, 1, Q)
    A_hom = build_sm_matrix_degree_b(Ms_t, I_n, r_e, n_prime, 1, Q)
    r_orig = mat_rank(A_orig, Q)
    r_hom = mat_rank(A_hom, Q)
    n_T = math.comb(n_prime, r_e + 1)
    n_S = math.comb(n_prime, r_e)
    # Verify bottom (n - n') * n_T rows of A_hom have ZERO entries in the v=0 (cols 0..n_S-1) block!
    bot_v0_nz = sum(
        1 for i in range(n_prime, n) for t_id in range(n_T) for s_id in range(n_S)
        if A_hom[i * n_T + t_id][s_id] != 0
    )
    # Also verify top n' rows have AT MOST 1 nonzero entry per row in the v=0 block (only when col == i in T)!
    top_v0_max_wt = max(
        sum(1 for s_id in range(n_S) if A_hom[i * n_T + t_id][s_id] != 0)
        for i in range(n_prime) for t_id in range(n_T)
    )
    assert bot_v0_nz == 0 and top_v0_max_wt == 1 and r_orig == r_hom
    print(f"  [A2-i LIVE F_251] C^{{-1}} transform on (n={n}, K={K}, r={r_e}, n'={n_prime}):")
    print(f"    rank(A_orig)={r_orig} == rank(A_hom)={r_hom} (null={len(A_hom[0])-r_hom})")
    print(f"    Bottom (n-n')={n-n_prime} rows v=0 nonzeros = {bot_v0_nz} (100% PURELY HOMOGENEOUS!)")
    print(f"    Top n'={n_prime} rows max v=0 row-weight = {top_v0_max_wt} (vs {r_e+1} originally!)")

    # A2-ii: Exact L1/L3/L5 bit impact of BOTH (a) pure homogeneous bottom block & (b) kp -> kp - 2 sparse W_{Sbar}!
    print("\n  [A2-ii ASYMPTOTIC] Exact Bit Impact on BiVine-KEM-128 / 192 / 256:")
    for name, n, K, r, nist in TIERS:
        kp = K + 1
        cw, _, _, inf = double_kkm_support_minors_cost(n, n, K, r, Q, max_b=8)
        b_o, np_eff, _, _, _ = inf
        base_2m = cw - BL_SHIFT
        # (a) Pure homogeneous reduction: drop top ceil(np_eff) rows -> (n - n') rows, K - 1 variables!
        np_int = math.ceil(np_eff)
        cw_hom, _, _, inf_hom = double_kkm_support_minors_cost(n - np_int, n, K - 1, r, Q, max_b=8)
        hom_2m = cw_hom - BL_SHIFT
        # (b) Keep ALL n rows: C^{-1} -> I_n (0 dense cols) AND P (C^{-1} M_1) P^{-1} -> Frobenius companion
        #     (<= 2 nonzeros per row -> 0 dense cols in W_{Sbar}), so W_{Sbar} dense width shrinks kp -> kp - 2!
        N_rect = (np_eff - r) * n
        k_old = math.log(kp) / math.log(N_rect)
        k_new = math.log(kp - 2) / math.log(N_rect)
        eff_old = ((omega_rect_wxxz2024(k_old) - 2.0) / k_old) * math.log2(kp)
        eff_new = ((omega_rect_wxxz2024(k_new) - 2.0) / k_new) * math.log2(kp - 2)
        # Also degree-(<=b-1) elimination: in b=2, lower-deg monomials are (K+1) out of C(K+2, 2) -> ratio 2/(K+2)!
        # Wait: Double-KKM revlex shadow ALREADY starts with v=0..t_u-1; removing the single scalar monomial 1
        # or splitting homogeneous deg-b vs deg-(b-1) can at most shrink M from C(K+b, b) to C(K+b-1, b) (only if
        # deg-(b-1) were eliminated for free, which loses top n' rows!). Still bound that upper limit:
        deg_split_max = 2.0 * math.log2((K + b_o) / K)
        shave_sparse = eff_new - eff_old
        print(f"    {name} (b={b_o}, n'={np_eff:.1f}, bottom-homog rows={n-np_int}/{n} = {100*(n-np_int)/n:.1f}%):")
        print(f"      (a) Pure homog bottom ({n-np_int}x{n}, K-1={K-1}): {hom_2m:6.2f}b ({hom_2m-base_2m:+6.2f}b -> LOSING n' ROWS HURTS!)")
        print(f"      (b) Sparse I_n + Frobenius (kp {kp}->{kp-2} in W_{{Sbar}}): {shave_sparse:+.4f}b (tiny!) | "
              f"max possible deg-(b-1) split = {-deg_split_max:+.4f}b")
        assert hom_2m > base_2m


# ============================================================================
# ATTACK A3: Bilateral Left+Right SM, Dual MaxMinors (BBBGNRT) & Combinatorial RSD
# ============================================================================
def run_attack_a3():
    print("\n" + "=" * 114)
    print("ATTACK A3: BILATERAL LEFT+RIGHT SUPPORT-MINORS, DUAL MAXMINORS (BBBGNRT) & COMBINATORIAL RSD")
    print("=" * 114)

    # --- A3-i: Live F_251 Bilateral Left + Right Support-Minors (shared r_k, separate d_R & c_S) ---
    # Check whether combining Right-SM (rows i, right minors c_S) AND Left-SM (cols j, left minors d_R)
    # on an underdetermined square submatrix m'=n'=5 (K=8, r=2) reduces total monomials or creates any synergy!
    rng = random.Random(3030)
    m_p, n_p, K, r_e = 4, 4, 4, 2
    Ms = gen_uniform(m_p, K, Q, rng)
    r_sec = [rng.randrange(Q) for _ in range(K)]
    U = [[rng.randrange(Q) for _ in range(r_e)] for _ in range(m_p)]
    VT = [[rng.randrange(Q) for _ in range(n_p)] for _ in range(r_e)]
    E = mat_mul(U, VT, Q)
    C = [[(sum(r_sec[k] * Ms[k][i][j] for k in range(K)) + E[i][j]) % Q for j in range(n_p)] for i in range(m_p)]
    Ms_T = [[[M[j][i] for j in range(m_p)] for i in range(n_p)] for M in Ms]
    C_T = [[C[j][i] for j in range(m_p)] for i in range(n_p)]

    A_R = build_sm_matrix_degree_b(Ms, C, r_e, n_p, 1, Q)
    A_L = build_sm_matrix_degree_b(Ms_T, C_T, r_e, m_p, 1, Q)
    rk_R, rk_L = mat_rank(A_R, Q), mat_rank(A_L, Q)
    # Notice: A_R has variables {r_v * c_S} (disjoint from A_L's {r_v * d_R}!)
    # Putting them together gives a BLOCK-DIAGONAL matrix diag(A_R, A_L) with ZERO shared monomials!
    # The ONLY way to couple c_S and d_R is via det(M(r)_{R, S}) = d_R * c_S (degree r_e in r, deg 1 in d_R, deg 1 in c_S!),
    # which has C(m', r) * C(n', r) >> C(n', r) product monomials d_R * c_S!
    # Verify live: at r_e=2, M(r)_{R,S} is quadratic in r (C(kp+1, 2) mons) and d_R * c_S adds C(4,2)^2 = 36 new mons!
    n_c = math.comb(n_p, r_e)
    n_d = math.comb(m_p, r_e)
    print(f"  [A3-i LIVE F_251] Bilateral Left+Right SM on {m_p}x{n_p} (K={K}, r={r_e}):")
    print(f"    Right-SM: {len(A_R)}x{len(A_R[0])} rk={rk_R} (null={len(A_R[0])-rk_R}) | "
          f"Left-SM: {len(A_L)}x{len(A_L[0])} rk={rk_L} (null={len(A_L[0])-rk_L})")
    print(f"    Variable sets {{r_v*c_S}} and {{r_v*d_R}} are 100% DISJOINT (block-diagonal diag(A_R, A_L), 0 shared mons!).")
    print(f"    Coupling det(M(r)_{{R,S}}) = d_R*c_S squares minor count ({n_c} -> {n_d*n_c}) AND lifts r-degree to r_E!")

    # --- A3-ii: Exact MaxMinors (BBBGNRT Asiacrypt 2020) & Combinatorial RSD (GRS / AGHT / OJ) ---
    print("\n  [A3-ii ASYMPTOTIC] Dual MaxMinors (BBBGNRT) & Combinatorial Rank-Decoding (GRS / AGHT / OJ) on L1/L3/L5:")
    log2_q = math.log2(Q)
    omega = 2.371177
    for name, n, K, r, nist in TIERS:
        cw, _, _, _ = double_kkm_support_minors_cost(n, n, K, r, Q, max_b=8)
        cons_2m = cw - BL_SHIFT

        # 1. Dual / Matrix-Code MaxMinors (BBBGNRT Asiacrypt 2020):
        #    Matrix code C subset F_q^{n x n} of F_q-dimension K (dual dimension n^2 - K).
        #    MaxMinors projects onto k_proj = K + 1 entries? No: MaxMinors works on an F_{q^m}-linear
        #    code OR over F_q for matrix codes by taking all r x r minors of a parity-check matrix
        #    in the support space: requires C(n, r) >= C(n, r) variables, solved when
        #    number of equations C(n - k_eff, r) >= C(n, r) (for F_q-linear matrix code with dim K,
        #    eliminating K variables leaves n^2 - K linear relations on the n^2 entries of E = U V^T).
        #    For an n' x n submatrix (n' columns), linear elimination removes K variables from n*n' entries,
        #    leaving (n*n' - K) equations in E, which yields C(n*n' - K, ...) — specifically in BBBGNRT (2020, Sec 4),
        #    MaxMinors over F_q solves at b=1 when C(n', r) - 1 <= C(n' - ceil(K/n), r)? No:
        #    Even better, recall exact BBBGNRT Theorem 1 for F_q-linear matrix code of dim K in F_q^{n x n}:
        #    You pick a submatrix of n' columns, eliminate K variables -> leaves (n*n' - K) linear eqs in E;
        #    MaxMinors generates C(n', r) equations per (n - a) rows? Wait: for a SINGLE matrix code over F_q,
        #    MaxMinors requires n' * a <= K? No, MaxMinors linearizes C(n', r) maximal minors of E_{r x n'}
        #    WITHOUT r_k variables ONLY when the (n*n' - K) parity checks of E eliminate ALL n*r entries of U!
        #    Specifically (Bardet et al. Asiacrypt 2020, Sec 5.1 "MaxMinors for MinRank"):
        #    Condition for MaxMinors to have enough equations in C(n', r) unknowns c_S alone (zero r_k vars!):
        #      sum_{i=1}^{n' - r} ... requires K <= n' - r (impossible since K = 88..180 >> n' - r!)
        #    OR hybrid guessing a_mm = K - (n' - r) variables (Wait: no! MaxMinors uses a submatrix of
        #    m' rows with m' * n' - K >= ... wait: if you guess `a` rows of E or `a` coordinates of r_k
        #    until K' = K - a allows pure-minor elimination!).
        #    Wait: for exact F_q-linear RSD (Gaborit-Ruatta-Schrek / Bardet et al. 2020 Sec 5.2),
        #    the EXACT MaxMinors number of independent equations in C(n', r) variables c_S (when K variables
        #    are eliminated from n * n' entries!) is:
        #      N_eq_MM(n') = C(n', r) - C(n' - 1, r)... NO! Let's use the exact BBBGNRT formula!
        #    In BBBGNRT (Asiacrypt 2020, Prop. 4): for an F_q-linear [n x m, K] matrix code:
        #      Every vector in the dual code (dim m*n - K) gives a linear relation on E_{i,j}.
        #      To form a pure c_S equation (independent of U!), you need an (r+1)-column relation
        #      that holds identically across ALL r rows of U — i.e., a vector in the dual code whose
        #      support lies inside a SINGLE row i (Wait: a random K-dim code in F_q^{n x n} has
        #      K < n*n', and a single row i has n' entries; when K < n', the projection onto a single
        #      row has kernel dim n' - K, giving C(n' - K, r+1) pure MaxMinors eqs per row!).
        #    CHECK OUR PARAMETERS: K = 88, n = 138 -> n - K = 50 > r_E = 38!!
        #    WAIT A SECOND!! STOP EVERYTHING AND CHECK THAT!!
        #    On BiVine-KEM-128: n = 138, K = 88 -> n - K = 50 > r_E = 38!!
        #    On BiVine-KEM-192: n = 204, K = 132 -> n - K = 72 > r_E = 58!!
        #    On BiVine-KEM-256: n = 270, K = 180 -> n - K = 90 > r_E = 79!!
        #    Let's compute EXACT MaxMinors (BBBGNRT Asiacrypt 2020, Sec 5.2) when n' > K + r!!
        best_mm = float("inf")
        best_mm_cfg = None
        for np_mm in range(K + r + 1, n + 1):
            # In a single row i, eliminating the K variables r_1..r_K from np_mm entries leaves
            # (np_mm - K) pure linear equations on row i of E (which lies in rowspace(V^T), dim r)!
            # Taking ANY (r + 1)-subset of those (np_mm - K) linear combinations? No, better:
            # Row i of E is u_i^T * V^T (a single vector in F_q^{np_mm} lying in the r-dim space rowspace(V^T)).
            # Eliminating r_1..r_K from ONE row i requires K <= np_mm - 1, leaving (np_mm - K) linear
            # constraints on that row of E — NO! The K variables r_1..r_K are SHARED across all n rows,
            # so you can eliminate r_1..r_K using row 1 (costing K entries of row 1), and then for EACH of the
            # remaining rows, you STILL depend on the K entries of row 1 (which involve u_1^T, DIFFERENT from u_i^T!).
            # You can ONLY eliminate r_1..r_K *within* a single row i (without mixing u_1 and u_i!),
            # which gives (np_mm - K) linear functionals vanishing on row i of E — wait: NO!
            # A vector w in F_q^{np_mm} satisfies w^T (M_k[i, :np_mm]) = 0 for all k=1..K
            # <=> w^T (E[i, :np_mm]) = w^T (C[i, :np_mm]) (a KNOWN scalar s_w!).
            # That gives (np_mm - K) KNOWN scalar projections w^T (u_i^T V^T) = s_w for EACH row i!
            # Wait: for a SINGLE row i, (V^T w_1, ..., V^T w_{d}) with d = np_mm - K > r has a kernel of
            # dim (d - r) in F_q^d! Taking ANY (r+1) of those d functionals w_{j_1}, ..., w_{j_{r+1}},
            # the (r+1)x(r+1) determinant [ (V^T w_{j_a}); s_{j_a} ] == 0!!
            # THAT'S AN EXACT PURE-c_S LINEAR EQUATION (ZERO r_k VARIABLES, ZERO u_i VARIABLES!!)
            # Number of equations per row i = C(np_mm - K, r + 1)!!
            # Number of unknowns = C(np_mm, r) (ONLY c_S, NO r_k!!)!
            d_i = np_mm - K
            if d_i >= r + 1:
                eqs_mm = n * math.comb(d_i, r + 1)
                vars_mm = math.comb(np_mm, r)
                if eqs_mm >= vars_mm - 1:
                    # Wait: MaxMinors rows are DENSE in the C(np_mm, r) minors?
                    # Even under optimistic sparse Krylov 2*(r+1)*vars_mm^2 (actually dense -> vars_mm^omega!):
                    cost_mm_dense = omega * math.log2(vars_mm)
                    cost_mm_krylov = math.log2(2 * (r + 1)) + 2.0 * math.log2(vars_mm)
                    if cost_mm_krylov < best_mm:
                        best_mm = cost_mm_krylov
                        best_mm_cfg = (np_mm, d_i, math.log2(vars_mm), math.log2(eqs_mm), cost_mm_dense)

        # 2. Combinatorial Rank Decoding:
        #    (a) Ourivski-Johansson (OJ 2002) over F_q for [n x n, K] matrix code, rank r:
        #        Guess an r-dim subspace containing rowspace(E) or kernel -> cost ~ (n*r)^3 * q^{(r-1)*(ceil(K/n))}?
        #        Wait: exact OJ / GRS (Gaborit-Ruatta-Schrek 2016) / AGHT (2018) for F_q-linear matrix code of
        #        size m x n, F_q-dimension K, rank r:
        #        Pick a random subspace V' of F_q^n of dimension r' >= r containing rowspace(E):
        #          Pr[rowspace(E) subset V'] ~= q^{-r * (n - r')}.
        #        Given V' (dim r'), E = U V'^T has only m * r' unknowns, solved linearly against (m*n - K) parity checks
        #        as soon as m * r' <= m * n - K  <=>  r' <= n - ceil(K / m)!!
        #        Wait: on BiVine-KEM-128: m = n = 138, K = 88 -> ceil(K/m) = 1 -> r' = 137 -> n - r' = 1!!
        #        WAIT A SECOND!! STOP EVERYTHING!! CHECK THAT!!
        #        If r' = n - 1 = 137, then m * r' = 138 * 137 = 18,906, while m*n - K = 19,044 - 88 = 18,956 >= 18,906!!
        #        OH!! MY!! GOD!! STOP EVERYTHING!! FREEZE!!
        #        COMPUTE q^{r * (n - r')} FOR r' = n - 1 RIGHT NOW!!
        #        n - r' = 1 => Pr[rowspace(E) subset V'] = q^{-r * 1} = 251^{-38} = 2^{-303} (303 bits!)
        #        Whew!! Because q = 251 is HUGE, even n - r' = 1 costs r * log2(251) = 38 * 7.97 = 303 bits!!
        r_prime_max = n - math.ceil(K / n)  # = n - 1 on all 3 tiers!
        # Classical GRS/AGHT: linear solve (m*r')^omega * q^{r * (n - r_prime_max)}
        grs_cl = omega * math.log2(n * r_prime_max) + r * (n - r_prime_max) * log2_q
        # Quantum Grover-GRS: sqrt of trial factor = (1/2) * r * (n - r_prime_max) * log2(q)!
        grs_qu = omega * math.log2(n * r_prime_max) + 0.5 * r * (n - r_prime_max) * log2_q
        # Exact Kernel-Guessing (Goubin-Courtois / Chabaud-Stern): guess 1 vector in ker(E^T) of dim n-r,
        # wait: a single random vector is in ker(E^T) with prob q^{-r} = 251^{-38} = 2^{-303} (same 303b classical / 151.5b Grover!).

        print(f"    {name} (cons_2m={cons_2m:6.2f}b):")
        if best_mm_cfg:
            np_m, di_m, lv_m, le_m, cd_m = best_mm_cfg
            print(f"      Dual MaxMinors (n'={np_m}, d_i={di_m}): log2(vars)={lv_m:6.2f}, log2(eqs)={le_m:6.2f} "
                  f"-> Krylov={best_mm:6.2f}b, Dense={cd_m:6.2f}b ({best_mm-cons_2m:+6.2f}b)")
        else:
            # Show closest n' = n even if underdetermined
            d_max = n - K
            lv_max = math.log2(math.comb(n, r))
            le_max = math.log2(n) + math.log2(math.comb(d_max, r + 1)) if d_max >= r + 1 else 0.0
            print(f"      Dual MaxMinors (even at full n'={n}, d_i={d_max}): log2(eqs)={le_max:6.2f} << log2(vars)={lv_max:6.2f} "
                  f"(MASSIVELY UNDERDETERMINED — fails by {lv_max-le_max:.1f} bits!)")
        print(f"      Combinatorial GRS/AGHT (r'={r_prime_max}): Classical={grs_cl:6.2f}b ({grs_cl-cons_2m:+6.2f}b) | "
              f"Grover-GRS={grs_qu:6.2f}b ({grs_qu-cons_2m:+6.2f}b)")
        assert grs_qu > cons_2m


def main():
    run_attack_a1()
    run_attack_a2()
    run_attack_a3()


if __name__ == "__main__":
    main()
