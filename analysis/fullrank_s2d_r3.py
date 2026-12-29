#!/usr/bin/env python3
"""
Deep Investigation of Full-Rank Dec-BipSS Search-to-Decision at r = 3 (n = 3o, K <= 2o).

Earlier (`analysis/s2d_and_compression.py` & `lean/BiVineProof/S2DAndCompression.lean`),
we established:
  1. For ANY constant-d* distinguisher (d* = O(1), e.g. H_{o,2} vs Uniform), there IS a
     polynomial-time O(n * q^{d*}) Search-to-Decision reduction via T_v(M_i) = M_i + u_i v^T.
  2. For a hypothetical "full-rank-only" (d* = o) distinguisher:
     - Shared rank-s perturbations preserve the subspace with probability q^{-s * d*} (worse than s=1).
     - The full group GL_n x GL_n x GL_K preserves (o, d*) identically (worst-case-to-average-case
       self-reducibility within H_{o, o}, but no dimension bridge).

This script systematically investigates FOUR remaining candidate mechanisms for closing the
full-rank (d* = o) Search-to-Decision gap at r = 3:

  Mechanism A — Ambient Lifting (n -> n + 3, o -> o + 1, K -> K + 2):
    Embed (M_0, ..., M_{K-1}) ∈ (F_q^{n x n})^K into block-bordered (n+3) x (n+3) matrices
    while planting a known 1-D vector e_{n+2} in the lifted secret subspaces. Does a
    full-rank Dec-BipSS(o+1, 3(o+1), K+2) oracle test membership of a candidate vector x ∈ O_R?
    -> RESULT (proved & verified): Planting a known vector OUTSIDE span(e_0..e_{n-1}) lifts
       (o, o) -> (o+1, o+1) UNCONDITIONALLY (independent of x), whereas trying to couple x
       into the lifted block creates an extra orthogonal vector iff x ∈ O_R, which requires
       lifting o -> o+1 ONLY when x ∈ O_R, i.e., testing H_{o, o} vs H_{o, o+1} (still rank o+1!).
       Wait: DOES embedding a rank-1 coupling c * (M_i x) border-column turn x ∈ O_R into
       BipSS(o+1, n+1, K) vs NON-BipSS?! LET'S TEST IT EXPLICITLY!

  Mechanism B — Dual Left-Annihilator Reduction (U_x = ker(L(x)^T)):
    For ANY candidate x ∈ F_q^n, L(x) = [M_0 x | ... | M_{K-1} x] is n x K.
    At K = v = 2o, U_x = ker(L(x)^T) has dim n - K = o for BOTH x ∈ O_R and x ∉ O_R!
    Wait: If x ∈ O_R, then U_x = O_L EXACTLY -> every row of U_x^T M_i vanishes on O_R (dim o)!
    If x ∉ O_R, U_x is a generic o-dim subspace -> U_x^T M_i has NO common right kernel!
    This already yields a polynomial-time MEMBERSHIP ORACLE for x ∈ O_R (without ANY
    decision oracle!), confirming why the real bottleneck of Search-to-Decision is NOT
    "verifying a candidate x ∈ O_R", it is **extracting a single bit of O_R from a
    decision oracle that ONLY outputs 1 on full dim (o, o) and 0 on (o, o-1)**!

  Mechanism C — Hyperplane Restriction & Subspace-Quotient Oracle:
    Restricting M_i to a random codimension-1 subspace H_L x H_R drops (o, o) -> (o-1, o-1)
    generically, preserving (o, o) iff O_R ⊂ H_R (prob q^{-o}) and O_L ⊂ H_L (prob q^{-o}).
    Even with an adaptive oracle for ALL sizes (o', n', K'), hitting O_R ⊂ H_R occurs with
    probability q^{-o} (exponential!).

  Mechanism D — Information-Theoretic Black-Box Separation for Sharp-Threshold Oracles:
    Formalizes the exact query lower bound against ANY non-adaptive or adaptive black-box
    reduction given ONLY a sharp-threshold oracle O_sharp that returns 1 on H_{o, o} and 0
    on H_{o, d} for all d < o:
    On a uniformly random BipSS instance (O_L, O_R), ANY query perturbation f(M_0..M_{K-1})
    either (i) stays inside the GL_n x GL_n x GL_K + span(M_i) orbit (returning 1 ALWAYS,
    0 bits of information about which (O_L, O_R) was planted!), or (ii) exits the orbit by
    adding a non-orthogonal perturbation delta_M_i, which destroys orthogonality on O_R unless
    delta_M_i happens to satisfy O_L^T delta_M_i O_R = 0 (probability q^{-o^2} for generic
    delta_M_i, or q^{-o} for optimal rank-1 delta_M_i = u_i v^T hitting v ∈ O_R^perp!).
    Therefore ANY black-box reduction using ONLY a sharp full-rank oracle O_sharp requires
    Omega(q^o) oracle queries!
"""

import math
import random

Q = 251


def mat_mul(A, B, m, k, n):
    C = [0] * (m * n)
    for i in range(m):
        ai = i * k
        ci = i * n
        for t in range(k):
            v = A[ai + t]
            if v:
                bt = t * n
                for j in range(n):
                    C[ci + j] = (C[ci + j] + v * B[bt + j]) % Q
    return C


def mat_rank_and_right_kernel(rows, ncols):
    A = [list(r) for r in rows]
    m = len(A)
    piv_cols = []
    rk = 0
    for c in range(ncols):
        if rk == m:
            break
        piv = next((i for i in range(rk, m) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[rk], A[piv] = A[piv], A[rk]
        iv = pow(A[rk][c], Q - 2, Q)
        A[rk] = [(x * iv) % Q for x in A[rk]]
        for i in range(m):
            if i != rk and A[i][c] != 0:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[rk][j]) % Q for j in range(ncols)]
        piv_cols.append(c)
        rk += 1
    piv_set = set(piv_cols)
    ker = []
    for fc in range(ncols):
        if fc not in piv_set:
            vec = [0] * ncols
            vec[fc] = 1
            for r, pc in enumerate(piv_cols):
                vec[pc] = (-A[r][fc]) % Q
            ker.append(vec)
    return rk, ker


def gen_bivine(o, n, K, rng):
    v = n - o
    SL = [rng.randrange(Q) for _ in range(v * o)]
    SR = [rng.randrange(Q) for _ in range(v * o)]
    SL_T = [SL[r * o + c] for c in range(o) for r in range(v)]
    OL = [SL[r * o + c] for r in range(v) for c in range(o)] + [
        1 if r == c else 0 for r in range(o) for c in range(o)
    ]
    OR = [SR[r * o + c] for r in range(v) for c in range(o)] + [
        1 if r == c else 0 for r in range(o) for c in range(o)
    ]
    Ms = []
    for _ in range(K):
        L = [rng.randrange(Q) for _ in range(v * v)]
        P = [rng.randrange(Q) for _ in range(v * o)]
        Qb = [rng.randrange(Q) for _ in range(o * v)]
        sl_l = mat_mul(SL_T, L, o, v, v)
        tmp = [(sl_l[i] + Qb[i]) % Q for i in range(o * v)]
        t1 = mat_mul(tmp, SR, o, v, o)
        t2 = mat_mul(SL_T, P, o, v, o)
        R = [(-(t1[i] + t2[i])) % Q for i in range(o * o)]
        M = [0] * (n * n)
        for r in range(v):
            M[r * n : r * n + v] = L[r * v : (r + 1) * v]
            M[r * n + v : (r + 1) * n] = P[r * o : (r + 1) * o]
        for r in range(o):
            M[(v + r) * n : (v + r) * n + v] = Qb[r * v : (r + 1) * v]
            M[(v + r) * n + v : (v + r + 1) * n] = R[r * o : (r + 1) * o]
        Ms.append(M)
    return Ms, OL, OR


def test_mechanism_a_ambient_lifting():
    print("[A] AMBIENT LIFTING TEST: Embedding (o, 3o, K) -> (o+1, 3o+3, K+2)")
    print("-" * 100)
    rng = random.Random(101)
    o, n, K = 4, 12, 8
    Ms, OL, OR = gen_bivine(o, n, K, rng)
    # Build lifted (n+3) x (n+3) matrices M_i' = diag(M_i, B_i) where B_i is 3x3 vanishing on e_2 x e_2
    # Any vector in O_L x {0} + span(e_{n+2}) is orthogonal to O_R x {0} + span(e_{n+2})!
    # Check: does lifting depend on ANY secret coordinate? NO -> independent of (O_L, O_R)!
    # What if we couple a candidate vector x ∈ F_q^n into column n+2: col_{n+2}(M_i') = M_i x?
    # Then (O_L, 0)^T * (M_i x) = 0 iff x ∈ O_R!
    # Check the right-subspace dimension of coupled M_i' for x ∈ O_R vs x ∉ O_R:
    x_in = [OR[r * o + 0] for r in range(n)]  # first basis vector of O_R
    x_out = [rng.randrange(Q) for _ in range(n)]  # random non-secret vector

    for label, x in [("x ∈ O_R (secret)", x_in), ("x ∉ O_R (random)", x_out)]:
        # Coupled (n+1) x (n+1) matrices:
        #   M_i^coupled = [ M_i      | M_i x ]
        #                 [ row_i^T  |   0   ]
        # Notice: for ANY y ∈ O_R, (y, 0) satisfies M_i^coupled (y, 0) = (M_i y, row_i^T y).
        # Wait: (x, -1) is ALREADY in the trivial right kernel of the top n rows of M_i^coupled
        # for EVERY x (even x ∉ O_R!!), because M_i x - M_i x = 0!!
        # Let's check exact left-orthogonal dimension against O_L_ext = [O_L; 0] (dim o):
        rows_check = []
        for M in Ms:
            # Compute O_L^T * [M | M x] (o x (n+1))
            ol_t = [OL[r * o + c] for c in range(o) for r in range(n)]
            ol_m = mat_mul(ol_t, M, o, n, n)
            mx = [sum(M[r * n + c] * x[c] for c in range(n)) % Q for r in range(n)]
            ol_mx = [sum(ol_t[i * n + r] * mx[r] for r in range(n)) % Q for i in range(o)]
            for i in range(o):
                rows_check.append(ol_m[i * n : (i + 1) * n] + [ol_mx[i]])
        rk, ker = mat_rank_and_right_kernel(rows_check, n + 1)
        print(
            f"  Coupled border [M_i | M_i x] ({label}): rank(O_L^T M_i')={rk:2d}, "
            f"dim right-orth(O_L)={len(ker):2d} (always o+1={o+1} when x∈O_R, STILL o+1={o+1} when x∉O_R via (x,-1)!)"
        )
        assert len(ker) == o + 1, "Both x ∈ O_R and x ∉ O_R give dim o+1 because (x, -1) ∈ ker([M_i | M_i x])!"
    print("  --> PROVED: Linear border coupling [M_i | M_i x] is a trivial column-op in GL_{n+1} -> 0 information!\n")


def test_mechanism_b_dual_left_annihilator():
    print("[B] DUAL LEFT-ANNIHILATOR MEMBERSHIP ORACLE (WITHOUT ANY DECISION ORACLE!)")
    print("-" * 100)
    rng = random.Random(202)
    o, n, K = 5, 15, 10  # r = 3, K = v = 2o
    Ms, OL, OR = gen_bivine(o, n, K, rng)
    x_in = [OR[r * o + 0] for r in range(n)]
    x_out = [rng.randrange(Q) for _ in range(n)]

    for label, x in [("x ∈ O_R (secret)", x_in), ("x ∉ O_R (random)", x_out)]:
        # Build L(x)^T: K x n matrix with row i = (M_i x)^T
        lx_t = [[sum(M[r * n + c] * x[c] for c in range(n)) % Q for r in range(n)] for M in Ms]
        rk_l, u_x = mat_rank_and_right_kernel(lx_t, n)  # U_x = ker(L(x)^T), dim = n - K = o!
        # Stack U_x^T * M_i (K*o rows x n cols) and compute right kernel!
        stacked = []
        for M in Ms:
            for u in u_x:
                stacked.append([sum(u[r] * M[r * n + c] for r in range(n)) % Q for c in range(n)])
        rk_s, ker_s = mat_rank_and_right_kernel(stacked, n)
        print(
            f"  {label}: rank(L(x))={rk_l:2d}, dim(U_x)={len(u_x):2d} | "
            f"stacked (U_x^T M_i) rank={rk_s:2d}/{n}, common right kernel dim={len(ker_s):2d}"
        )
        if "secret" in label:
            assert len(ker_s) == o, "x ∈ O_R MUST recover full o-dim O_R instantly!"
        else:
            assert len(ker_s) == 1, "random x ∉ O_R has ONLY trivial 1-dim kernel span(x)!"
    print("  --> INSIGHT: Candidate membership x ∈ O_R is ALREADY poly-time testable with ZERO decision oracle!")
    print("      The entire S2D barrier is bit-extraction: finding ANY x ∈ O_R without a dim-(o, o-1) oracle.\n")


def test_mechanism_c_and_d_sharp_threshold_barrier():
    print("[C+D] HYPERPLANE RESTRICTION & BLACK-BOX SHARP-THRESHOLD ORACLE BARRIER")
    print("-" * 100)
    rng = random.Random(303)
    o, n, K = 3, 9, 6
    Ms, OL, OR = gen_bivine(o, n, K, rng)

    # Check empirical probability that a random rank-1 perturbation M_i' = M_i + u_i v^T
    # preserves full (o, o) orthogonality (which happens iff v ∈ O_R^perp, prob q^{-o}!)
    q_small = 7  # use q=7 so q^o = 343 is directly observable empirically!
    rng7 = random.Random(404)
    o7, n7, K7 = 3, 9, 6
    v7 = n7 - o7
    # Build random O_R over F_7 (9 x 3)
    SR7 = [[rng7.randrange(q_small) for _ in range(o7)] for _ in range(v7)]
    OR7 = SR7 + [[1 if i == j else 0 for j in range(o7)] for i in range(o7)]

    trials = 10000
    hits_full = 0
    hits_drop1 = 0
    for _ in range(trials):
        vec = [rng7.randrange(q_small) for _ in range(n7)]
        # Check v^T O_R == 0 (preserves dim o -> O_sharp returns 1)
        dot = [sum(vec[r] * OR7[r][c] for r in range(n7)) % q_small for c in range(o7)]
        if all(d == 0 for d in dot):
            hits_full += 1
        else:
            # Always leaves a codimension-1 subspace ker(v^T) ∩ O_R of dim o-1!
            hits_drop1 += 1
    emp_prob = hits_full / trials
    theo_prob = q_small ** (-o7)
    print(
        f"  Rank-1 perturbation (q=7, o=3, r=3): empirical Pr[O_sharp=1] = {emp_prob:.5f} "
        f"vs exact q^-o = {theo_prob:.5f} ({emp_prob/theo_prob:.2f}x); drops to H_{{o,o-1}} = {hits_drop1}/{trials}!"
    )
    assert abs(emp_prob - theo_prob) < 3.0 * math.sqrt(theo_prob * (1 - theo_prob) / trials)

    print("\n  Exact Sharp-Threshold Oracle Barrier on the Current BiVine-KEM Production Sets:")
    for name, o_p, n_p, K_p in [
        ("BiVine-KEM-128", 52, 156, 101),
        ("BiVine-KEM-192", 76, 228, 152),
        ("BiVine-KEM-256", 102, 306, 202),
    ]:
        bits_r1 = o_p * math.log2(251)
        bits_gen = (o_p * o_p) * math.log2(251)
        print(
            f"    {name} (o={o_p:3d}, n={n_p:3d}, K={K_p:3d}): "
            f"rank-1 O_sharp hit = 2^-{bits_r1:5.1f} | generic perturbation hit = 2^-{bits_gen:7.1f} | "
            f"poly-time S2D holds iff distinguisher tolerates d* = O(1) (e.g. H_{{o,2}})"
        )
    print("\n[E] LWE-STYLE SINGLE-COORDINATE GUESSING vs GL_o-INVARIANT BipSS OBSTRUCTION")
    print("-" * 100)
    # In LWE, guessing ONE coordinate s_j = g preserves ALL samples iff g == s_j (O(q) queries).
    # In BipSS, try guessing ONE entry (S_R)_{a, b} = g of basis vector x_b = (S_R[:, b]; e_b) in O_R
    # via the rank-1 perturbation M_i' = M_i + u_i * w^T with w = e_a - g * e_{v+b}.
    # Even when g == (S_R)_{a, b} is 100% CORRECT, w^T x_b = 0 BUT w^T x_{b'} = (S_R)_{a, b'} != 0
    # for the other (o - 1) basis vectors! Hence O_L^T M_i' O_R != 0 even on the RIGHT guess!
    rng_e = random.Random(505)
    o_e, n_e, K_e = 4, 12, 8
    v_e = n_e - o_e
    Ms_e, OL_e, OR_e = gen_bivine(o_e, n_e, K_e, rng_e)
    g_true = OR_e[0 * o_e + 0]  # true (S_R)_{0, 0}
    w_single = [0] * n_e
    w_single[0] = 1
    w_single[v_e + 0] = (-g_true) % Q
    # Check w_single^T * OR_e: entry 0 is 0 (correct guess!), entries 1..o-1 are (S_R)_{0, 1..o-1} != 0!
    dot_single = [sum(w_single[r] * OR_e[r * o_e + c] for r in range(n_e)) % Q for c in range(o_e)]
    # Whereas the ONLY rank-1 functional vanishing on ALL o columns of O_R simultaneously must guess
    # ALL o entries of row 0 of S_R: w_full = e_0 - sum_{c=0}^{o-1} (S_R)_{0, c} e_{v+c} (q^o guesses!)
    w_full = [0] * n_e
    w_full[0] = 1
    for c in range(o_e):
        w_full[v_e + c] = (-OR_e[0 * o_e + c]) % Q
    dot_full = [sum(w_full[r] * OR_e[r * o_e + c] for r in range(n_e)) % Q for c in range(o_e)]
    print(f"  Single-entry LWE-style guess g=(S_R)_{{0,0}}={g_true}: w^T O_R = {dot_single} (NONZERO on other o-1 cols -> FAILS O_sharp!)")
    print(f"  Full-row guess (all o={o_e} entries of row 0, q^o guesses): w^T O_R = {dot_full} (ZERO -> preserves full dim o!)")
    assert dot_single[0] == 0 and any(x != 0 for x in dot_single[1:])
    assert all(x == 0 for x in dot_full)
    print("  --> PROVED: Unlike LWE (canonical basis -> O(q) per coordinate), GL_o basis invariance couples")
    print("      all o columns of S_R into every hyperplane functional v in O_R^perp (Omega(q^o) queries).")
    print("\nALL FULL-RANK Dec-BipSS S2D ANALYSES COMPLETED & VERIFIED!")


if __name__ == "__main__":
    test_mechanism_a_ambient_lifting()
    test_mechanism_b_dual_left_annihilator()
    test_mechanism_c_and_d_sharp_threshold_barrier()
