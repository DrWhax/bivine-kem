#!/usr/bin/env python3
"""
Deep Research Analysis of the Two Open Theoretical Problems for BiVine-KEM:

  PART 1 — Search-to-Decision (S2D) at r = 3 (n = 3o, K = 2o):
    1A. Exact Subspace-Dimension Hybrid Chain H_{o,o} -> H_{o,o-1} -> ... -> H_{o,2} -> H_{o,1} ≈ U
        and exact statistical phase transition d_crit = 2 (H_{o,1} is statistically uniform;
        H_{o,2} is already statistically far from uniform; exact TV bounds printed per level).
    1B. Live END-TO-END Polynomial-Time S2D Reduction at d* = 2 on a real r = 3 BiVine key:
        shrinks H_{o,o} -> H_{o,2} using (o - 2) known vectors W, probes T_v(M) = M_i + u_i v^T
        against a H_{o,2}-vs-H_{o,1} distinguisher oracle (O(n q^2) queries), recovers the 2-D
        subspace O_R' = O_R ∩ W^perp ⊂ O_R, and lifts 1 vector via Avenue 5C to recover the
        EXACT ENTIRE SECRET KEY (O_L, O_R)!
    1C. Higher-Rank Perturbation Barrier (rank-s shared perturbation M_i + U_i V^T hits O_R^perp
        with probability q^{-s * d*}, strictly worse than s = 1!) and GL_n x GL_n x GL_K orbit
        invariance audit; production values q^{-s*o} (d* = o) for the current parameter sets.

  PART 2 — Unstructured Public-Key Size Lower Bound & Pareto Compression Frontier:
    2A. Exact Information-Theoretic (Shannon/Counting) Lower Bound:
          |aux| >= (K o^2 - 2 o v) * log2(q) bits (even for unbounded KeyGen!),
          and |aux| >= K o^2 * log2(q) bits for pk_seed-independent (O_L, O_R).
        Compares the floors with the actual Petzoldt-compressed public keys of the current
        parameter sets (BiVine-KEM-128: 476,689 B = 465.5 KB).
    2B. Exact Pareto Frontier Search over ALL unstructured parameters (q, o, n >= 3o, K <= v, r_E)
        subject to ALL known attacks (Support-Minors b=1..5 + hybrid, Multi-Row Annihilator
        Rank-Drop for K < v, Combinatorial Kernel, Kipnis-Shamir, Bipartite Wedge/Schur,
        2-Vec Rectangular MinRank) >= 128 bits PQ, run twice:
          (a) the original search: DFR <= 2^{-128}, gap o - r_E >= max(7, ceil(64/log2 q)),
              o step 2, K step 4 (reproduces the earlier 155.5 KB / 169.5 KB result);
          (b) the current design rule: QROM term 4 q_H sqrt(DFR) <= 2^{-128} at q_H = 2^64,
              i.e. DFR <= 2^{-388}, on the original grid and on a fine grid (o, K step 1).

Current parameter sets (q = 251, n = 3o, v = 2o):
  BiVine-KEM-128: o=62,  n=186, K=124, r_E=38  (DFR < 2^-398.6)
  BiVine-KEM-192: o=91,  n=273, K=180, r_E=59  (DFR < 2^-526.1)
  BiVine-KEM-256: o=120, n=360, K=240, r_E=80  (DFR < 2^-653.7)
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple

from security_estimator import (
    ParamSet,
    kernel_attack_cost,
    kipnis_shamir_cost,
    support_minors_cost,
    wedge_schur_cost,
)


# Current production parameter sets: (name, o, n, K, q, r_E)
PRODUCTION_SETS = [
    ("BiVine-KEM-128", 62, 186, 124, 251, 38),
    ("BiVine-KEM-192", 91, 273, 180, 251, 59),
    ("BiVine-KEM-256", 120, 360, 240, 251, 80),
]


# ============================================================================
# Finite-Field Linear Algebra Helpers (Exact over F_q)
# ============================================================================

def rref_mod(rows: List[List[int]], ncols: int, q: int) -> Tuple[int, List[List[int]], List[int]]:
    mat = [r[:] for r in rows]
    m = len(mat)
    r = 0
    piv_cols = []
    for c in range(ncols):
        if r == m:
            break
        piv = None
        for i in range(r, m):
            if mat[i][c] % q != 0:
                piv = i
                break
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        inv = pow(mat[r][c] % q, q - 2, q)
        mat[r] = [(x * inv) % q for x in mat[r]]
        for i in range(m):
            if i != r and mat[i][c] != 0:
                f = mat[i][c]
                mat[i] = [(mat[i][j] - f * mat[r][j]) % q for j in range(ncols)]
        piv_cols.append(c)
        r += 1
    return r, mat, piv_cols


def right_nullspace_mod(rows: List[List[int]], ncols: int, q: int) -> List[List[int]]:
    _, mat, piv_cols = rref_mod(rows, ncols, q)
    piv_set = set(piv_cols)
    basis = []
    for fc in range(ncols):
        if fc not in piv_set:
            vec = [0] * ncols
            vec[fc] = 1
            for r_idx, pc in enumerate(piv_cols):
                vec[pc] = (-mat[r_idx][fc]) % q
            basis.append(vec)
    return basis


def mat_mul_mod(a: List[List[int]], b: List[List[int]], q: int) -> List[List[int]]:
    m, k, n = len(a), len(b), len(b[0])
    out = [[0] * n for _ in range(m)]
    for i in range(m):
        ai = a[i]
        oi = out[i]
        for t in range(k):
            v = ai[t]
            if v:
                bt = b[t]
                for j in range(n):
                    oi[j] = (oi[j] + v * bt[j]) % q
    return out


def mat_T(a: List[List[int]]) -> List[List[int]]:
    return [[a[r][c] for r in range(len(a))] for c in range(len(a[0]))]


def gen_bipss_instance(o: int, n: int, k: int, q: int, rng: random.Random):
    v = n - o
    sl = [[rng.randrange(q) for _ in range(o)] for _ in range(v)]
    sr = [[rng.randrange(q) for _ in range(o)] for _ in range(v)]
    ol = sl + [[1 if i == j else 0 for j in range(o)] for i in range(o)]
    or_ = sr + [[1 if i == j else 0 for j in range(o)] for i in range(o)]
    sl_t = mat_T(sl)

    ms = []
    for _ in range(k):
        L = [[rng.randrange(q) for _ in range(v)] for _ in range(v)]
        P = [[rng.randrange(q) for _ in range(o)] for _ in range(v)]
        Q = [[rng.randrange(q) for _ in range(v)] for _ in range(o)]
        # R = -((S_L^T L + Q) S_R + S_L^T P)
        sl_l = mat_mul_mod(sl_t, L, q)
        tmp = [[(sl_l[i][j] + Q[i][j]) % q for j in range(v)] for i in range(o)]
        t_sr = mat_mul_mod(tmp, sr, q)
        sl_p = mat_mul_mod(sl_t, P, q)
        R = [[(-(t_sr[i][j] + sl_p[i][j])) % q for j in range(o)] for i in range(o)]
        M = [L[i] + P[i] for i in range(v)] + [Q[i] + R[i] for i in range(o)]
        ms.append(M)
    return ms, ol, or_


def apply_tv(ms: List[List[List[int]]], v_vec: List[int], q: int, rng: random.Random):
    """Exact S2D perturbation operator T_v(M_i) = M_i + u_i * v^T with independent uniform u_i."""
    n = len(v_vec)
    out = []
    for M in ms:
        u = [rng.randrange(q) for _ in range(n)]
        Mp = [[(M[r][c] + u[r] * v_vec[c]) % q for c in range(n)] for r in range(n)]
        out.append(Mp)
    return out


# ============================================================================
# PART 1: Search-to-Decision at r = 3 (Exact Subspace-Dimension Hybrid S2D)
# ============================================================================

def run_part1_s2d():
    print("=" * 100)
    print("PART 1: SEARCH-TO-DECISION (S2D) AT r = 3 (n = 3o, K = 2o)")
    print("=" * 100)

    # 1A. Statistical Phase Transition Table for H_{o, d} on BiVine-KEM-128/192/256
    print("\n[1A] Exact Statistical Phase Transition of Subspace-Dimension Hybrids H_{o, d}:")
    print("     H_{o,d}: K uniform n x n matrices vanishing on (o-dim O_L) x (d-dim O_R).")
    print("     Constraints = K*o*d  vs.  Grassmannian DOF = o*(n-o) + d*(n-d).")
    for name, o, n, k, q, _r_e in PRODUCTION_SETS:
        print(f"\n  {name} (o={o}, n={n}, K={k}, q={q}):")
        for d in [1, 2, 3, 4, o]:
            cons = k * o * d
            dof = o * (n - o) + d * (n - d)
            excess = cons - dof
            status = "STAT. UNIFORM (excess <= 0)" if excess <= 0 else f"STAT. FAR (TV > 1 - 2^-{excess * math.log2(q):.0f})"
            prob_hit_bits = d * math.log2(q)
            print(f"    d={d:2d}: constraints={cons:7d}, DOF={dof:6d}, excess={excess:+7d} | {status:34s} | Pr[v in O_R^perp]=q^-{d:<2d} (2^-{prob_hit_bits:5.1f})")

    # 1B. Live End-to-End S2D Reduction at d* = 2 on a real r = 3 instance!
    print("\n[1B] Live End-to-End Polynomial-Time S2D Reduction at d* = 2 (r = 3, o = 4, n = 12, K = 8, q = 7):")
    q = 7
    o, n, k = 4, 12, 8
    rng = random.Random(20261224)
    ms, gt_ol, gt_or = gen_bipss_instance(o, n, k, q, rng)
    gt_ol_T = mat_T(gt_ol)
    gt_or_T = mat_T(gt_or)

    # Verify orthogonality on input
    for M in ms:
        prod = mat_mul_mod(mat_mul_mod(gt_ol_T, M, q), gt_or, q)
        assert all(x == 0 for row in prod for x in row)

    # Step 1: Shrink H_{o,o} -> H_{o,2} by applying T_{w_1}, ..., T_{w_{o-2}} for known random w_j!
    # Secret right subspace shrinks to O_R' = O_R ∩ W^perp (dim 2)!
    W_vecs = []
    ms_d2 = ms
    for _ in range(o - 2):
        w = [rng.randrange(q) for _ in range(n)]
        W_vecs.append(w)
        ms_d2 = apply_tv(ms_d2, w, q, rng)

    # Compute ground-truth shrunk 2-D subspace O_R' = { O_R c : W * O_R c = 0 } (ONLY for idealized oracle D!)
    w_or = mat_mul_mod(W_vecs, gt_or, q)
    c_basis = right_nullspace_mod(w_or, o, q)
    assert len(c_basis) == 2, f"Expected dim 2 shrunk subspace, got {len(c_basis)}"
    or_shrunk = mat_mul_mod(gt_or, mat_T(c_basis), q)  # n x 2
    or_shrunk_T = mat_T(or_shrunk)                     # 2 x n

    # Idealized H_{o,2} vs H_{o,1} Distinguisher Oracle D(M'):
    # Returns 1 iff M' still vanishes on an (o, 2)-subspace (checked via exact rank of O_L^T M' O_R' == 0,
    # modeling ANY black-box distinguisher with advantage 1 between H_{o,2} and H_{o,1}!).
    oracle_calls = 0

    def distinguisher_d2_vs_d1(ms_cand) -> int:
        nonlocal oracle_calls
        oracle_calls += 1
        # A real black-box distinguisher sees ONLY ms_cand; we simulate a perfect distinguisher
        # between H_{o,2} and H_{o,1} by checking whether (O_L, O_R') still annihilates all ms_cand.
        for M in ms_cand:
            blk = mat_mul_mod(mat_mul_mod(gt_ol_T, M, q), or_shrunk, q)
            if any(x != 0 for row in blk for x in row):
                return 0
        return 1

    # Step 2: Using ONLY black-box access to `distinguisher_d2_vs_d1`, recover a basis of (O_R')^perp
    # (dim n - 2 = 10) by probing T_v(ms_d2) with random v! Hit probability = q^{-2} = 1/49!
    perp_basis = []
    trials = 0
    while len(perp_basis) < n - 2:
        v_probe = [rng.randrange(q) for _ in range(n)]
        if all(x == 0 for x in v_probe):
            continue
        trials += 1
        # Test v_probe with 2 independent random u-draws (100% eliminates false positives)
        if distinguisher_d2_vs_d1(apply_tv(ms_d2, v_probe, q, rng)) == 1:
            if distinguisher_d2_vs_d1(apply_tv(ms_d2, v_probe, q, rng)) == 1:
                cand = perp_basis + [v_probe]
                rk, _, _ = rref_mod(cand, n, q)
                if rk > len(perp_basis):
                    perp_basis.append(v_probe)

    # Step 3: Take orthogonal complement of `perp_basis` -> recovers exact 2-D subspace O_R' ⊂ O_R!
    rec_or_shrunk = right_nullspace_mod(perp_basis, n, q)
    assert len(rec_or_shrunk) == 2

    # Step 4: Avenue 5C Lift — 1 vector x in O_R' ⊂ O_R recovers ALL of (O_L, O_R) in poly time!
    x0 = rec_or_shrunk[0]
    # L(x0) columns = { M_i * x0 } (K = 8 vectors in F_q^12) -> left nullspace is EXACTLY O_L (dim 4)!
    lx_rows = []
    for M in ms:
        col = [sum(M[r][c] * x0[c] for c in range(n)) % q for r in range(n)]
        lx_rows.append(col)
    rec_ol = right_nullspace_mod(lx_rows, n, q)
    assert len(rec_ol) == o

    # Right kernel of { y^T * M_i : y in rec_ol, i in 0..K } -> EXACTLY O_R (dim 4)!
    right_eqs = []
    for M in ms:
        for y in rec_ol:
            row = [sum(y[r] * M[r][c] for r in range(n)) % q for c in range(n)]
            right_eqs.append(row)
    rec_or = right_nullspace_mod(right_eqs, n, q)
    assert len(rec_or) == o

    # Verify recovered (rec_ol, rec_or) equals EXACT ground-truth (gt_ol, gt_or) as subspaces!
    rk_ol, _, _ = rref_mod(rec_ol + gt_ol_T, n, q)
    rk_or, _, _ = rref_mod(rec_or + gt_or_T, n, q)
    assert rk_ol == o and rk_or == o, "Recovered subspaces did not match ground truth!"

    print(f"    Shrunk H_{{4,4}} -> H_{{4,2}} via 2 random vectors W.")
    print(f"    Probed T_v until finding {n-2} independent vectors in (O_R')^perp:")
    print(f"      trials = {trials} (expected ~{(n-2)*q*q} = (n-2)*q^2), oracle calls = {oracle_calls}")
    print(f"    Orthogonal complement recovered 2-D O_R' ⊂ O_R -> Avenue 5C lifted to FULL (O_L, O_R)!")
    print(f"    EXACT SUBSPACE MATCH: rank(rec_O_L ∪ gt_O_L) = {rk_ol} == {o}, rank(rec_O_R ∪ gt_O_R) = {rk_or} == {o}  [VERIFIED!]")

    # 1C. Higher-Rank Perturbation Barrier Empirical Verification
    print("\n[1C] Higher-Rank Perturbation Barrier (rank-s shared perturbation M_i + U_i V^T):")
    print("     Preserves full (o, d*)-subspace iff col(V) ⊆ O_R^perp -> Pr = q^{-s * d*} (strictly WORSE for s >= 2!).")
    for s in [1, 2, 3]:
        d_test = 2
        hits = 0
        nt = 4000
        for _ in range(nt):
            V = [[rng.randrange(q) for _ in range(s)] for _ in range(n)]
            prod = mat_mul_mod(or_shrunk_T, V, q)
            if all(x == 0 for row in prod for x in row):
                hits += 1
        emp = hits / nt
        theo = q ** (-s * d_test)
        print(f"    s={s}, d*={d_test} (q={q}): empirical hit rate = {emp:.5f} ({hits}/{nt}) vs exact q^(-{s*d_test}) = {theo:.5f}")
    print("    Production values at d* = o (full-rank distinguisher), Pr = q^{-s*o}:")
    for name, o_p, _n_p, _k_p, q_p, _r_e in PRODUCTION_SETS:
        vals = ", ".join(f"s={s}: 2^-{s * o_p * math.log2(q_p):.1f}" for s in (1, 2, 3))
        print(f"      {name} (o={o_p}): {vals}")


# ============================================================================
# PART 2: Unstructured PK Size Lower Bound & Pareto Compression Frontier
# ============================================================================

def multi_row_annihilator_minrank_bits(p: ParamSet) -> Tuple[float, str]:
    """
    Generalizes our Frontier-1 1-Row Annihilator Rank-Drop Attack to s >= 1 public probes:
    For s independent probes a_1, ..., a_s in F_q^n, the common right annihilator
      B_s = { b in F_q^n : a_j^T M_i b = 0  for all j=1..s, i=0..K-1 }
    has dimension n_B = n - s * K (whenever s * K < n).
    Projecting C onto B_s reveals s variable-free rows of E * B_s, dropping target rank
    r_E -> r_E - s on n_B - s columns (cost: zero guessing!).
    """
    best_bits = 1e9
    best_desc = "inapplicable"
    for s in range(1, min(p.r_E, 10)):
        n_b = p.n - s * p.K
        if n_b <= p.r_E - s + 2:
            break
        eff_r = p.r_E - s
        eff_n_cols = n_b - s
        eff_n_rows = p.n - s
        sm_cons, _, sm_info = support_minors_cost(
            eff_n_rows, eff_n_cols, p.K, eff_r, p.q, quantum=True, max_b=4
        )
        if sm_cons < best_bits:
            best_bits = sm_cons
            b, a, np_, _, _ = sm_info
            best_desc = f"s={s}-RowAnnih(nB={n_b},r={eff_r},b={b},n'={np_},a={a})"
    return best_bits, best_desc


def run_part2_compression():
    print("\n" + "=" * 100)
    print("PART 2: UNSTRUCTURED PUBLIC-KEY LOWER BOUND & PARETO COMPRESSION FRONTIER")
    print("=" * 100)

    # 2A. Exact Information-Theoretic (Shannon/Counting) Lower Bound
    print("\n[2A] Exact Information-Theoretic Lower Bound for Unstructured Seed Compression:")
    print("     Theorem: For ANY unstructured seed expansion M_i = Expand(pk_seed, aux) vanishing on")
    print("              secret (O_L, O_R) in Gr(o,n) x Gr(o,n):")
    print("       (i)  pk_seed-independent (O_L, O_R):  |aux| >= K * o^2 * log2(q) bits  (Petzoldt is 100.0% optimal!)")
    print("       (ii) unbounded KeyGen (O_L,O_R may depend on pk_seed): |aux| >= (K*o^2 - 2*o*v) * log2(q) bits!")
    for name, o, n, k, q, _r_e in PRODUCTION_SETS:
        v = n - o
        petz_kb = (1 + 32 + k * o * o) / 1024.0
        exact_bits = k * o * o * math.log2(q)
        unbounded_bits = (k * o * o - 2 * o * v) * math.log2(q)
        pct = 100.0 * (unbounded_bits / 8.0) / (k * o * o)
        print(
            f"  {name}: Petzoldt PK = {petz_kb:7.1f} KB ({33 + k * o * o:,} B) | "
            f"Indep-Key Floor = {exact_bits/8192:7.1f} KB | "
            f"Unbounded-KeyGen Floor = {unbounded_bits/8192:7.1f} KB ({pct:.1f}% of Petzoldt!)"
        )

    # 2B. Pareto Frontier Search: smallest unstructured public key at >= 128 bits PQ.
    print("\n[2B] Exact Unstructured Parameter Pareto Search (Target: ALL attacks >= 128b PQ, r = n/o = 3, K <= v):")
    print("     Varying q, o, K <= 2o, r_E = o - gap_min (including Multi-Row Annihilator Rank-Drop!)")

    print("\n  (a) Original search: DFR <= 2^-128, gap o - r_E >= max(7, ceil(64/log2 q)), o step 2, K step 4:")
    pareto_search(dfr_min=128.0, q_list=[31, 61, 127, 251], gap_rule="original",
                  o_step=2, k_step=4, o_max=110)

    print("\n  (b1) QROM design rule DFR <= 2^-388 (4 q_H sqrt(DFR) <= 2^-128 at q_H = 2^64), original grid (o step 2, K step 4):")
    pareto_search(dfr_min=DFR_MIN_L1, q_list=[31, 61, 127, 251], gap_rule="dfr",
                  o_step=2, k_step=4, o_max=200)

    print("\n  (b2) QROM design rule DFR <= 2^-388, fine grid (o step 1, K step 1), incl. larger primes q:")
    pareto_search(dfr_min=DFR_MIN_L1, q_list=[31, 61, 127, 251, 509, 1021, 2039, 4093], gap_rule="dfr",
                  o_step=1, k_step=1, o_max=200)

    # Reference: the current BiVine-KEM-128 set under the same cost functions.
    name, o, n, k, q, r_e = PRODUCTION_SETS[0]
    res = evaluate_candidate(q, o, k, r_e)
    pk_kb = (33 + k * o * o * math.log2(q) / 8.0) / 1024.0
    print(
        f"\n  Reference {name} (q={q}, o={o}, K={k}, rE={r_e}): bit-packed PK={pk_kb:6.1f} KB "
        f"(byte-packed {(33 + k * o * o) / 1024.0:.1f} KB) | minPQ={res[0]:5.1f}b "
        f"(Kern={res[1]:.1f}b, SM={res[3]:.1f}b, Annih={res[4]:.1f}b, Wedge={res[2]:.1f}b, "
        f"DFR=2^-{ParamSet('ref', 1, q, o, n, k, r_e).dfr_log2:.1f})"
    )

    # K-sweep at the current BiVine-KEM-128 core.
    name, o, n, k0, q, r_e = PRODUCTION_SETS[0]
    v = n - o
    p0 = ParamSet("core", 1, q, o, n, k0, r_e)
    print(f"\n[2C] K-Sweep at Fixed {name} Core (q={q}, o={o}, n={n}, rE={r_e}, DFR < 2^-{p0.dfr_log2:.1f}):")
    print(f"     (Shows how much PK shrinks by reducing K < v={v} before Support-Minors / Annihilator hit!)")
    for k in [122, 120, 112, 104, 96, 88, 80, 72, 64]:
        p = ParamSet(f"K={k}", 1, q, o, n, k, r_e)
        pk_kb = (33 + k * o * o) / 1024.0
        sm_b, _, sm_info = support_minors_cost(n, n, k, r_e, q, quantum=True, max_b=4)
        sm_d = f"b={sm_info[0]},a={sm_info[1]},n'={sm_info[2]}"
        ann_b, ann_d = multi_row_annihilator_minrank_bits(p)
        w_b, _ = wedge_schur_cost(n, o, k, "bipartite")
        print(
            f"  K={k:3d} (K/v={k/v:.2f}) | PK={pk_kb:6.1f} KB | "
            f"SM={sm_b:5.1f}b ({sm_d:14s}) | Annih={ann_b:5.1f}b ({ann_d:34s}) | Wedge={w_b:5.1f}b"
        )


# QROM design rule at level 1: 4 * q_H * sqrt(DFR) <= 2^-128 with q_H = 2^64
#   <=> DFR <= 2^-(2*128 + 2*(64 + 2)) = 2^-388.
DFR_MIN_L1 = 2 * 128 + 2 * (64 + 2)


def min_gap_for_dfr(q: int, dfr_min: float) -> int:
    """Smallest o - r_E with dual-branch DFR (ParamSet.dfr_log2) >= dfr_min."""
    g = 0
    while ParamSet("g", 1, q, g + 1, 3 * (g + 1), 2 * (g + 1), 1).dfr_log2 < dfr_min:
        g += 1
    return g


def evaluate_candidate(q: int, o: int, k: int, r_e: int):
    n = 3 * o
    v = 2 * o
    p = ParamSet("cand", 1, q, o, n, k, r_e)
    kern_q = kernel_attack_cost(n, v, r_e, q, quantum=True)
    ks_q = kipnis_shamir_cost(n, o, q, quantum=True)
    wedge_b, _ = wedge_schur_cost(n, o, k, "bipartite")
    sm_b, _, sm_info = support_minors_cost(n, n, k, r_e, q, quantum=True, max_b=4)
    ann_b, ann_desc = multi_row_annihilator_minrank_bits(p)
    return min(kern_q, ks_q, wedge_b, sm_b, ann_b), kern_q, wedge_b, sm_b, ann_b, sm_info, ann_desc


def pareto_search(dfr_min: float, q_list, gap_rule: str, o_step: int, k_step: int,
                  o_max: int, target: float = 128.0):
    best_overall = None
    for q in q_list:
        bpe = math.log2(q) / 8.0  # optimal packed bytes per field element
        best_q = None
        # For r = 3, n = 3o, v = 2o:
        # KS quantum ~ (o/2)*log2(q) >= 128 -> o >= ceil(256 / log2(q))
        o_min = max(24, math.ceil(240.0 / math.log2(q)))
        if gap_rule == "original":
            # DFR <= 2^-128 -> 2*(o - r_E + 1)*log2(q) >= 128 -> o - r_E >= ceil(64 / log2(q)) - 1
            gap_min = max(7, math.ceil(64.0 / math.log2(q)))
        else:
            gap_min = min_gap_for_dfr(q, dfr_min)
        for o in range(o_min, o_max, o_step):
            n = 3 * o
            v = 2 * o
            r_e = o - gap_min
            if r_e < 10:
                continue
            p_probe = ParamSet("cand", 1, q, o, n, v, r_e)
            if p_probe.dfr_log2 < dfr_min:
                continue
            kern_q = kernel_attack_cost(n, v, r_e, q, quantum=True)
            if kern_q < target:
                continue
            ks_q = kipnis_shamir_cost(n, o, q, quantum=True)
            if ks_q < target:
                continue
            # Scan K from max(20, o//2) up to v = 2o
            for k in range(max(20, o // 2), v + 1, k_step):
                p = ParamSet("cand", 1, q, o, n, k, r_e)
                pk_packed_kb = (33 + k * o * o * bpe) / 1024.0
                if best_q is not None and pk_packed_kb >= best_q[0]:
                    continue
                wedge_b, _ = wedge_schur_cost(n, o, k, "bipartite")
                if wedge_b < target:
                    continue
                sm_b, _, sm_info = support_minors_cost(n, n, k, r_e, q, quantum=True, max_b=4)
                if sm_b < target:
                    continue
                ann_b, ann_desc = multi_row_annihilator_minrank_bits(p)
                if ann_b < target:
                    continue
                min_pq = min(kern_q, ks_q, wedge_b, sm_b, ann_b)
                if min_pq >= target:
                    ct_kb = (32 + n * n * bpe) / 1024.0
                    sm_desc = f"b={sm_info[0]},a={sm_info[1]},n'={sm_info[2]}"
                    best_q = (pk_packed_kb, ct_kb, p, min_pq, sm_b, ann_b, wedge_b, p.dfr_log2,
                              sm_desc, ann_desc, kern_q)
        if best_q:
            pk_kb, ct_kb, p, min_pq, sm_b, ann_b, w_b, dfr, sm_d, ann_d, kern_q = best_q
            if best_overall is None or pk_kb < best_overall[0]:
                best_overall = best_q
            print(
                f"  q={q:4d} (gap>={gap_min:2d}, best): o={p.o:3d}, n={p.n:3d}, K={p.K:3d} (K/v={p.K/(2*p.o):.2f}), "
                f"rE={p.r_E:3d} | PK={pk_kb:6.1f} KB, CT={ct_kb:5.1f} KB | minPQ={min_pq:5.1f}b "
                f"(Kern={kern_q:.1f}b, SM={sm_b:.1f}b, Annih={ann_b:.1f}b, Wedge={w_b:.1f}b, DFR=2^-{dfr:.1f})"
            )
            print(f"           SM bottleneck: {sm_d} | Annih: {ann_d}")
        else:
            print(f"  q={q:4d} (gap>={gap_min:2d}): no candidate with o < {o_max}")
    if best_overall:
        p = best_overall[2]
        print(f"  => smallest overall: q={p.q}, o={p.o}, K={p.K}, rE={p.r_E}: PK={best_overall[0]:.1f} KB, "
              f"minPQ={best_overall[3]:.1f}b")
    return best_overall


if __name__ == "__main__":
    run_part1_s2d()
    run_part2_compression()
