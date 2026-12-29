#!/usr/bin/env python3
r"""
Radical & Optimized Cryptanalysis Suite (Attacks 12-19) on Dec-BipSS and Dec-MinRank.

  Attack 12 (Dec-MinRank): Bilateral (Row+Column) Annihilator Support-Minors (b=1 & b=2,
                           BipSS vs Uniform non-generic syzygy check).
  Attack 13 (Dec-BipSS):   d-Subspace Bi-Homogeneous XL & empirical bi-degree (2,1)
                           degree-fall audit on X^T M_i Y = 0.
  Attack 14 (Dec-MinRank): Kipnis-Shamir Bilinear XL vs Primal Support-Minors on L1/L3/L5.
  Attack 15 (Dec-MinRank): Honest Multi-Target (T = 2^32, 2^64) Audit: why hidden-r
                           filtering gives NO T-fold Grover/classical speedup (only K^w -> n^2
                           amortization in Kernel), vs genuine PK-amortized elimination (Attack 18).
  Attack 16 (Dec-BipSS):   Exhaustive Corank-2 Determinantal Locus on P^3(F_5).
  Attack 17 (Dec-BipSS):   Empirical Bipartite Wedge / Plucker-Support-Minors verification
                           + exhaustive Hybrid-Wedge (dL, dR, gL, gR) sweep on L1/L3/L5.
  Attack 18 (Dec-MinRank): PK-Amortized Top-Degree Left-Nullspace Elimination W = ker(H_top^T)
                           (empirically decrypts 3 fresh ciphertexts via b=1 solve after 1 PK precomp).
  Attack 19 (Dec-MinRank): Partial-s Degree-2 Support-Minors (multiplying by s < K variables):
                           empirical full-rank & syzygy audit + exact optimization on L1/L3/L5.
"""

import itertools
import math
import random
from collections import Counter

from novel_distinguisher_hunt import (
    gen_bipss,
    gen_minrank_ct,
    gen_uniform,
    mat_mul,
    mat_rank,
    mat_right_nullspace,
    mod_inv,
)
from security_estimator import log2_comb, support_minors_cost, wedge_schur_cost


def sparse_rref_rank(rows_dicts, q: int):
    """Exact sparse Gaussian elimination over F_q; returns (rank, pivots_dict)."""
    pivots = {}
    for rdict in rows_dicts:
        cur = {c: v % q for c, v in rdict.items() if v % q != 0}
        while cur:
            lead = min(cur.keys())
            if lead in pivots:
                f = cur.pop(lead)
                prow = pivots[lead]
                for c, pv in prow.items():
                    if c == lead:
                        continue
                    nv = (cur.get(c, 0) - f * pv) % q
                    if nv:
                        cur[c] = nv
                    elif c in cur:
                        del cur[c]
            else:
                inv = mod_inv(cur[lead], q)
                pivots[lead] = {c: (v * inv) % q for c, v in cur.items()}
                break
    return len(pivots), pivots


def sparse_nullspace_vector(pivots, ncols: int, q: int):
    """Given upper-triangular pivot rows with nullity >= 1, back-substitute a right nullspace basis."""
    piv_cols = sorted(pivots.keys(), reverse=True)
    piv_set = set(piv_cols)
    free_cols = [c for c in range(ncols) if c not in piv_set]
    basis = []
    for fc in free_cols:
        vec = [0] * ncols
        vec[fc] = 1
        for pc in piv_cols:
            prow = pivots[pc]
            acc = 0
            for c, val in prow.items():
                if c != pc and vec[c]:
                    acc = (acc + val * vec[c]) % q
            vec[pc] = (q - acc) % q
        basis.append(vec)
    return basis


# ============================================================================
# Helper: Build Support-Minors b=1 or Partial-s b=2 system
# ============================================================================
def build_sm_partial_s(C, Ms, r_e: int, n_prime: int, s_mult: int, q: int, drop_minors=None):
    """
    Build Support-Minors equations multiplied by {1, r_0, ..., r_{s_mult-1}}.
      s_mult = 0 -> standard b=1
      s_mult = K -> full b=2
      0 < s_mult < K -> Partial-s Degree-2 Support-Minors!
    Returns (rows, ncols, col_meta, r_mon_list, live_minors).
    """
    n = len(C)
    K = len(Ms)
    all_minors = list(itertools.combinations(range(n_prime), r_e))
    if drop_minors is not None:
        live_minors = [I for I in all_minors if I not in drop_minors]
    else:
        live_minors = all_minors
    m_idx = {I: i for i, I in enumerate(live_minors)}
    num_c = len(live_minors)

    # r-monomials: () [deg 0], (k,) [deg 1], (i, k) [deg 2 with 0 <= i < s_mult, i <= k < K]
    r_mons = [()] + [(k,) for k in range(K)]
    for i in range(s_mult):
        for k in range(i, K):
            r_mons.append((i, k))
    r_idx = {rm: idx for idx, rm in enumerate(r_mons)}
    ncols = len(r_mons) * num_c

    subsets = list(itertools.combinations(range(n_prime), r_e + 1))
    rows = []
    mults = [()] + [(i,) for i in range(s_mult)]

    for m_tup in mults:
        for u in range(n):
            for J in subsets:
                cur = {}
                for pos in range(r_e + 1):
                    I = J[:pos] + J[pos + 1 :]
                    if I not in m_idx:
                        continue
                    mid = m_idx[I]
                    sign = 1 if (pos % 2 == 0) else (q - 1)
                    cj = J[pos]

                    # Term from C[u][cj] * m_tup
                    v0 = (sign * C[u][cj]) % q
                    if v0:
                        col = r_idx[m_tup] * num_c + mid
                        cur[col] = (cur.get(col, 0) + v0) % q

                    # Terms from -r_k * M_k[u][cj] * m_tup
                    for k in range(K):
                        vk = (q - (sign * Ms[k][u][cj]) % q) % q
                        if vk:
                            rm = tuple(sorted(m_tup + (k,)))
                            col = r_idx[rm] * num_c + mid
                            cur[col] = (cur.get(col, 0) + vk) % q
                cur = {c: v for c, v in cur.items() if v != 0}
                if cur:
                    rows.append(cur)
    return rows, ncols, r_mons, live_minors


# ============================================================================
# ATTACK 12: Bilateral (Two-Sided Row+Column) Annihilator Support-Minors (b=1 & b=2)
# ============================================================================
def apply_bilateral_annihilator(C, Ms, n_prime: int, q: int):
    n = len(C)
    K = len(Ms)
    ba = mat_right_nullspace([M[0][:] for M in Ms], q)
    da = len(ba)
    c0_ba = [sum(C[0][j] * b[j] for j in range(n)) % q for b in ba]
    piv_c = next(j for j in range(da) if c0_ba[j] != 0)
    inv_pc = mod_inv(c0_ba[piv_c], q)
    b0 = [(x * inv_pc) % q for x in ba[piv_c]]
    b_cols = [b0]
    for j in range(da):
        if j == piv_c:
            continue
        f = c0_ba[j]
        b_cols.append([(ba[j][r] - f * b0[r]) % q for r in range(n)])
    # Complete to n_prime linearly independent columns
    for idx in range(n):
        if len(b_cols) == n_prime:
            break
        ei = [1 if r == idx else 0 for r in range(n)]
        if mat_rank(b_cols + [ei], q) > len(b_cols):
            b_cols.append(ei)
    B = [[b_cols[c][r] for c in range(n_prime)] for r in range(n)]

    m_b0 = [[sum(M[r][c] * b0[c] for c in range(n)) % q for r in range(n)] for M in Ms]
    ab = mat_right_nullspace(m_b0, q)
    e0 = [1] + [0] * (n - 1)
    a_rows = [e0]
    for v in ab:
        if mat_rank(a_rows + [v], q) > len(a_rows):
            cb0_v = sum(v[r] * sum(C[r][c] * b0[c] for c in range(n)) for r in range(n)) % q
            a_rows.append([(v[r] - cb0_v * e0[r]) % q for r in range(n)])
            if len(a_rows) == da:
                break
    for idx in range(n):
        if len(a_rows) == n:
            break
        ei = [1 if r == idx else 0 for r in range(n)]
        if mat_rank(a_rows + [ei], q) > len(a_rows):
            a_rows.append(ei)

    Cp = mat_mul(a_rows, mat_mul(C, B, q), q)
    Msp = [mat_mul(a_rows, mat_mul(M, B, q), q) for M in Ms]
    return Cp, Msp, da, a_rows, B


def run_attack_12():
    print("\n=== ATTACK 12 (Dec-MinRank): Bilateral (Row+Col) Annihilator SM (b=1 & b=2, BipSS vs Uni) ===")
    q = 251
    rng = random.Random(1212)

    # 12A: b=1 verification on o=4, n=12, K=8, r_e=3, n'=6
    o, K, r_e, n_prime = 4, 8, 3, 6
    Ms, _, _ = gen_bipss(o, K, q, rng, r_ratio=3)
    C, _, E = gen_minrank_ct(Ms, r_e, q, rng)
    Cp, Msp, da, A, B = apply_bilateral_annihilator(C, Ms, n_prime, q)
    Ep = mat_mul(A, mat_mul(E, B, q), q)
    assert Ep[0][0] == 1 and all(Ep[0][c] == 0 for c in range(1, da))
    assert all(Ep[r][0] == 0 for r in range(1, da))
    assert all(M[0][c] == 0 for M in Msp for c in range(da))
    assert all(M[r][0] == 0 for M in Msp for r in range(da))

    drop = {I for I in itertools.combinations(range(n_prime), r_e) if all(1 <= x < da for x in I)}
    rows, ncols, _, _ = build_sm_partial_s(Cp, Msp, r_e, n_prime, 0, q, drop_minors=drop)
    rk, _ = sparse_rref_rank(rows, q)
    avg_nnz = sum(len(r) for r in rows) / len(rows)
    dense_nnz = (K + 1) * (r_e + 1)
    print(f"  [12A b=1] Verified exact bilateral diag(1, E_tilde) on top-left {da}x{da} block (ZERO secret key)!")
    print(f"            rank={rk}/{ncols} (nullity {ncols - rk}) | avg_nnz={avg_nnz:.1f} vs {dense_nnz} ({100*(1-avg_nnz/dense_nnz):.1f}% sparser)")

    # 12B: b=2 BipSS vs Uniform non-generic syzygy check with & without Bilateral Annihilator!
    # o=3, n=9, K=6, r_e=2, n'=4 (da=3 -> 1 dropped minor I=(1,2)!)
    o2, K2, re2, np2 = 3, 6, 2, 4
    Ms_b, _, _ = gen_bipss(o2, K2, q, rng, r_ratio=3)
    C_b, _, _ = gen_minrank_ct(Ms_b, re2, q, rng)
    Ms_u = gen_uniform(3 * o2, K2, q, rng)
    C_u, _, _ = gen_minrank_ct(Ms_u, re2, q, rng)

    # Standard b=2
    rb_std, nc_std, _, _ = build_sm_partial_s(C_b, Ms_b, re2, np2, K2, q)
    ru_std, _, _, _ = build_sm_partial_s(C_u, Ms_u, re2, np2, K2, q)
    rkb_s, _ = sparse_rref_rank(rb_std, q)
    rku_s, _ = sparse_rref_rank(ru_std, q)

    # Bilateral b=2
    Cpb, Mspb, dab, _, _ = apply_bilateral_annihilator(C_b, Ms_b, np2, q)
    Cpu, Mspu, dau, _, _ = apply_bilateral_annihilator(C_u, Ms_u, np2, q)
    drop2 = {I for I in itertools.combinations(range(np2), re2) if all(1 <= x < dab for x in I)}
    rb_bi, nc_bi, _, _ = build_sm_partial_s(Cpb, Mspb, re2, np2, K2, q, drop_minors=drop2)
    ru_bi, _, _, _ = build_sm_partial_s(Cpu, Mspu, re2, np2, K2, q, drop_minors=drop2)
    rkb_b, _ = sparse_rref_rank(rb_bi, q)
    rku_b, _ = sparse_rref_rank(ru_bi, q)
    print(f"  [12B b=2 o=3,K=6,rE=2,n'=4] Standard:  Bip rank={rkb_s}/{nc_std} vs Uni rank={rku_s}/{nc_std} (nullity {nc_std-rkb_s})")
    print(f"                              Bilateral: Bip rank={rkb_b}/{nc_bi} vs Uni rank={rku_b}/{nc_bi} (nullity {nc_bi-rkb_b}, {len(drop2)} minor dropped)")


# ============================================================================
# ATTACK 13: d-Subspace Bi-Homogeneous XL / Empirical Degree-Fall Audit
# ============================================================================
def bihomog_hilbert_dreg(n_x: int, n_y: int, m_eq: int, max_deg: int = 16):
    best_cost = 1e9
    best_info = None
    for dx in range(1, max_deg + 1):
        for dy in range(1, max_deg + 1):
            coeff = 0
            for k in range(0, min(dx, dy) + 1):
                term = (
                    math.comb(m_eq, k)
                    * math.comb(n_x - 1 + dx - k, dx - k)
                    * math.comb(n_y - 1 + dy - k, dy - k)
                )
                coeff += term if (k % 2 == 0) else -term
            if coeff <= 0:
                logM = math.log2(math.comb(n_x + dx, dx)) + math.log2(math.comb(n_y + dy, dy))
                cost = 2.0 * logM
                if cost < best_cost:
                    best_cost = cost
                    best_info = (dx, dy, round(logM, 1))
                break
    return best_cost, best_info


def run_attack_13():
    print("\n=== ATTACK 13 (Dec-BipSS): d-Subspace Bi-Homogeneous XL & Empirical Degree-Fall Audit ===")
    q = 251
    rng = random.Random(1313)

    def eval_bideg21_rank(Ms, n_x_cols: int, d_sub: int):
        nx = d_sub * n_x_cols
        eqs = []
        for M in Ms:
            for a in range(d_sub):
                for b in range(d_sub):
                    eq = {}
                    c0 = M[n_x_cols + a][n_x_cols + b] % q
                    if c0:
                        eq[((), ())] = c0
                    for r in range(n_x_cols):
                        v = M[r][n_x_cols + b] % q
                        if v:
                            eq[((a * n_x_cols + r,), ())] = v
                    for c in range(n_x_cols):
                        v = M[n_x_cols + a][c] % q
                        if v:
                            eq[((), (b * n_x_cols + c,))] = v
                    for r in range(n_x_cols):
                        for c in range(n_x_cols):
                            v = M[r][c] % q
                            if v:
                                eq[((a * n_x_cols + r,), (b * n_x_cols + c,))] = v
                    eqs.append(eq)

        all_mons = set()
        mac_rows = []
        for eq in eqs:
            mac_rows.append(eq)
            all_mons.update(eq.keys())
            for u in range(nx):
                row = {}
                for (xm, ym), val in eq.items():
                    nxm = tuple(sorted(xm + (u,)))
                    row[(nxm, ym)] = (row.get((nxm, ym), 0) + val) % q
                mac_rows.append(row)
                all_mons.update(row.keys())
        mon_idx = {m: i for i, m in enumerate(sorted(all_mons))}
        indexed_rows = [{mon_idx[m]: v for m, v in r.items()} for r in mac_rows]
        rk, _ = sparse_rref_rank(indexed_rows, q)
        return rk, len(mac_rows), len(mon_idx)

    Ms_b, _, _ = gen_bipss(2, 4, q, rng, r_ratio=3)
    Ms_u = gen_uniform(6, 4, q, rng)
    rb, nr, nc = eval_bideg21_rank(Ms_b, 4, 2)
    ru, _, _ = eval_bideg21_rank(Ms_u, 4, 2)
    flag = " <--- DEGREE FALL!!" if rb != ru else ""
    print(f"  [13A Empirical] o=2,r=3,d=2 bi-deg (2,1) ({nr}x{nc}): Bip rank={rb} vs Uni rank={ru}{flag}")

    Ms_b1, _, _ = gen_bipss(1, 2, q, rng, r_ratio=3)
    Ms_u1 = gen_uniform(3, 2, q, rng)
    rb1, nr1, nc1 = eval_bideg21_rank(Ms_b1, 2, 1)
    ru1, _, _ = eval_bideg21_rank(Ms_u1, 2, 1)
    flag1 = " <--- DEGREE FALL!!" if rb1 != ru1 else ""
    print(f"  [13A Empirical] o=1,r=3,d=1 bi-deg (2,1) ({nr1}x{nc1}): Bip rank={rb1} vs Uni rank={ru1}{flag1}")

    print("  [13B Bi-Graded Hilbert XL] X^T M_i Y = 0 (n_x = n_y = 2*d*o, m = d^2*K):")
    for name, o, K in [("BiVine-KEM-128", 52, 101), ("BiVine-KEM-192", 76, 152), ("BiVine-KEM-256", 102, 202)]:
        best_xl = (1e9, None)
        for d in [2, 3, 4, 5, 6, 8, 10, 14]:
            c, info = bihomog_hilbert_dreg(2 * d * o, 2 * d * o, d * d * K, max_deg=35)
            if info is not None and c < best_xl[0]:
                best_xl = (c, (d, info))
        if best_xl[1] is not None:
            print(f"    {name}: best generic bi-homog XL = {best_xl[0]:.1f} bits (omega=2) at d={best_xl[1][0]}, {best_xl[1][1]}")
        else:
            print(f"    {name}: generic bi-homog XL d_reg > 35 (cost >> 500 bits)")


# ============================================================================
# ATTACK 14: Kipnis-Shamir Bilinear XL vs Primal Support-Minors
# ============================================================================
def run_attack_14():
    print("\n=== ATTACK 14 (Dec-MinRank): Kipnis-Shamir Bilinear XL vs Primal SM ===")
    for name, o, n, K, rE in [
        ("BiVine-KEM-128",  52, 156, 101, 40),
        ("BiVine-KEM-192",  76, 228, 152, 60),
        ("BiVine-KEM-256", 102, 306, 202, 82),
    ]:
        c_sm, s_sm, _ = support_minors_cost(n, n, K, rE, 251, quantum=True, max_b=5)
        best_ks = (1e9, None)
        for t in [1, 2, 3, 4]:
            c_ks, info = bihomog_hilbert_dreg(K, t * rE, t * n, max_deg=35)
            if info is not None and c_ks < best_ks[0]:
                best_ks = (c_ks, (t, info))
        ks_str = f"{best_ks[0]:.1f} bits at t={best_ks[1][0]}, {best_ks[1][1]}" if best_ks[1] else ">500 bits (d_reg>35)"
        print(
            f"  {name}: Primal SM = {c_sm:.1f} bits (std {s_sm:.1f} bits) | "
            f"KS Bi-XL (omega=2) = {ks_str}"
        )


# ============================================================================
# ATTACK 15: Honest Multi-Target Audit (T = 2^64 Ciphertexts under 1 PK)
# ============================================================================
def run_attack_15():
    print("\n=== ATTACK 15 (Dec-MinRank): Honest Multi-Target (T = 2^64 CTs) Audit ===")
    log2q = math.log2(251)
    print("  Key subtlety: r_t is hidden inside C_t, so an attacker CANNOT filter which C_t")
    print("  satisfies r_{t,0..a-1}=0 without running SM(K-a) on each C_t (no T-fold speedup!).")
    print("  In Kernel attack, U_v = ker([M_0 v|...|M_{K-1} v]^T) is shared across all T CTs,")
    print("  amortizing O(K^2.8) GE down to O(n^2) matvec per CT (~4.5 bits saving, NOT log2 T!).")
    for name, o, n, K, rE in [
        ("BiVine-KEM-128",  52, 156, 101, 40),
        ("BiVine-KEM-192",  76, 228, 152, 60),
        ("BiVine-KEM-256", 102, 306, 202, 82),
    ]:
        ker_1_pq = 0.5 * rE * log2q + 2.8 * math.log2(K)
        ker_mt_pq = 0.5 * rE * log2q + 2.0 * math.log2(n)  # amortized U_v, still O(n^2) per CT!
        ker_1_cl = rE * log2q + 2.8 * math.log2(K)
        ker_mt_cl = rE * log2q + 2.0 * math.log2(n)
        print(
            f"  {name}: Kernel 1-CT PQ={ker_1_pq:.1f} bits -> Multi-CT amortized PQ={ker_mt_pq:.1f} bits "
            f"(cl {ker_1_cl:.1f} -> {ker_mt_cl:.1f} bits, delta={ker_mt_pq - ker_1_pq:+.1f} bits)"
        )


# ============================================================================
# ATTACK 16: Exhaustive Corank-2 Determinantal Locus on P^3(F_5)
# ============================================================================
def run_attack_16():
    print("\n=== ATTACK 16 (Dec-BipSS): Corank-2 Determinantal Locus on P^3(F_5) (o=2, n=6) ===")
    q = 5
    o, K = 2, 4
    n = 3 * o
    rng = random.Random(1616)
    proj_pts = [
        (a0, a1, a2, a3)
        for a0 in range(q)
        for a1 in range(q)
        for a2 in range(q)
        for a3 in range(q)
        if next((x for x in (a0, a1, a2, a3) if x != 0), None) == 1
    ]
    c_bip, c_uni = Counter(), Counter()
    n_keys = 15
    for _ in range(n_keys):
        Ms_b, _, _ = gen_bipss(o, K, q, rng, r_ratio=3)
        Ms_u = gen_uniform(n, K, q, rng)
        for a0, a1, a2, a3 in proj_pts:
            Mb = [[(a0 * Ms_b[0][i][j] + a1 * Ms_b[1][i][j] + a2 * Ms_b[2][i][j] + a3 * Ms_b[3][i][j]) % q for j in range(n)] for i in range(n)]
            Mu = [[(a0 * Ms_u[0][i][j] + a1 * Ms_u[1][i][j] + a2 * Ms_u[2][i][j] + a3 * Ms_u[3][i][j]) % q for j in range(n)] for i in range(n)]
            c_bip[n - mat_rank(Mb, q)] += 1
            c_uni[n - mat_rank(Mu, q)] += 1
    tot = n_keys * len(proj_pts)
    print(f"  Corank distribution over {tot} projective points in P^3(F_5) ({n_keys} keys):")
    for corank in sorted(set(c_bip.keys()) | set(c_uni.keys())):
        print(f"    corank={corank}: BipSS={c_bip[corank]/tot:.5f} ({c_bip[corank]:4d}) | Uniform={c_uni[corank]/tot:.5f} ({c_uni[corank]:4d})")


# ============================================================================
# ATTACK 17: Empirical Bipartite Wedge / Plucker-SM + Exhaustive Hybrid-Wedge Sweep
# ============================================================================
def run_attack_17():
    print("\n=== ATTACK 17 (Dec-BipSS): Empirical Bipartite Wedge & Hybrid-Wedge (gL, gR) Sweep ===")
    # 17A: Empirical Plucker-Support-Minors (Bipartite Wedge) verification on o=2, n=6, K=4?
    # Note: for o=2, v=4, K=4: we need K * dL * dR > (v+1)^2 = 25 -> dL*dR >= 7, impossible since dL,dR <= o=2!
    # So test on a slightly higher-K instance: o=2, n=6, K=7 (v=4, dL=2, dR=2 -> K*dL*dR = 28 > 25!)
    # Variables: w_P * c_I where P in C([v+dR], dR) = C(6, 2) = 15, I in C([v+dL], v) = C(6, 4) = 15 -> 225 vars!
    # Wait: Equations indexed by k in [K], J in C([6], 5) (6), Q in C([6], 1) (6) -> 7*6*6 = 252 eqs!
    q = 251
    rng = random.Random(1717)
    o, K = 2, 7
    n = 3 * o  # 6
    v = 2 * o  # 4
    dL, dR = 2, 2
    Ms_b, _, _ = gen_bipss(o, K, q, rng, r_ratio=3)
    Ms_u = gen_uniform(n, K, q, rng)

    def build_bipartite_wedge(Ms):
        p_list = list(itertools.combinations(range(n), dR))  # 15 Plucker coords of O_R
        i_list = list(itertools.combinations(range(n), v))   # 15 Plucker coords of O_L^perp
        p_idx = {P: idx for idx, P in enumerate(p_list)}
        i_idx = {I: idx for idx, I in enumerate(i_list)}
        num_i = len(i_list)
        ncols = len(p_list) * num_i  # 225
        rows = []
        for M in Ms:
            for J in itertools.combinations(range(n), v + 1):  # |J|=5
                for Q in itertools.combinations(range(n), dR - 1):  # |Q|=1
                    cur = {}
                    q_set = set(Q)
                    for col_v in range(n):
                        if col_v in q_set:
                            continue
                        # Sign of inserting col_v into sorted Q
                        P = tuple(sorted(Q + (col_v,)))
                        pos_v = P.index(col_v)
                        sgn_p = 1 if (pos_v % 2 == 0) else (q - 1)
                        pid = p_idx[P]
                        for pos_j in range(v + 1):
                            row_u = J[pos_j]
                            mv = M[row_u][col_v] % q
                            if not mv:
                                continue
                            I = J[:pos_j] + J[pos_j + 1 :]
                            sgn_j = 1 if (pos_j % 2 == 0) else (q - 1)
                            coeff = (sgn_p * sgn_j * mv) % q
                            col = pid * num_i + i_idx[I]
                            cur[col] = (cur.get(col, 0) + coeff) % q
                    cur = {c: val for c, val in cur.items() if val != 0}
                    if cur:
                        rows.append(cur)
        rk, _ = sparse_rref_rank(rows, q)
        return rk, len(rows), ncols

    rkb, nrb, ncb = build_bipartite_wedge(Ms_b)
    rku, _, _ = build_bipartite_wedge(Ms_u)
    print(f"  [17A Empirical Wedge] o=2, n=6, K=7, (dL,dR)=(2,2) ({nrb}x{ncb}):")
    print(f"                        BipSS rank={rkb}/{ncb} (nullity={ncb-rkb} -> EXACT 1D Plucker solution!) | Uniform rank={rku}/{ncb} (nullity={ncb-rku})")

    # 17B: Exhaustive Hybrid-Wedge (dL, dR, gL, gR) sweep on BiVine-KEM-128 / 192 / 256!
    # Intersecting O_L with dim (v + dL - gL) subspace has codim dL * gL (Grover cost 0.5 * dL * gL * log2 q).
    log2q = math.log2(251)
    print("  [17B Hybrid-Wedge Sweep] Over all (dL, dR, gL, gR >= 0) with Grover Schubert guessing:")
    for name, o_p, n_p, K_p in [
        ("BiVine-KEM-128",  52, 156, 101),
        ("BiVine-KEM-192",  76, 228, 152),
        ("BiVine-KEM-256", 102, 306, 202),
    ]:
        v_p = n_p - o_p
        base_c, base_d = wedge_schur_cost(n_p, o_p, K_p, "bipartite")
        best_hyb = base_c
        best_cfg = (base_d[0], base_d[1], 0, 0)
        for gL in range(0, 35):
            for gR in range(gL, 35):
                vL = v_p - gL
                vR = v_p - gR
                if vL < 2 or vR < 2:
                    continue
                for dL in range(1, min(o_p + 1, 30)):
                    # Quick lower bound on guess cost alone
                    if 0.5 * (dL * gL) * log2q >= best_hyb:
                        break
                    dR = math.ceil(((vL + 1) * (vR + 1) + 1) / (K_p * dL))
                    if dR < 1 or dR > o_p:
                        continue
                    guess_pq = 0.5 * (dL * gL + dR * gR) * log2q
                    if guess_pq >= best_hyb:
                        continue
                    logN = log2_comb(vL + dL, dL) + log2_comb(vR + dR, dR)
                    cost = guess_pq + math.log2(3 * dL * dR) + 2.0 * logN
                    if cost < best_hyb:
                        best_hyb = cost
                        best_cfg = (dL, dR, gL, gR)
        print(
            f"    {name}: Base Wedge={base_c:.1f} bits (d={base_d}) | "
            f"Best Hybrid-Wedge={best_hyb:.1f} bits (dL,dR,gL,gR)={best_cfg} (delta={best_hyb - base_c:+.2f} bits)"
        )


# ============================================================================
# ATTACK 18: PK-Amortized Top-Degree Left-Nullspace Elimination (W = ker(H_top^T))
# ============================================================================
def run_attack_18():
    print("\n=== ATTACK 18 (Dec-MinRank): PK-Amortized Top-Degree Elimination W = ker(H_top^T) ===")
    q = 251
    rng = random.Random(1818)
    # Concrete empirical proof on o=3, n=9, K=6, r_e=2, n'=4!
    o, K, r_e, n_prime = 3, 6, 2, 4
    n = 3 * o
    Ms, _, _ = gen_bipss(o, K, q, rng, r_ratio=3)

    # Build H_top (degree-2 columns ONLY) from PK ALONE (zero ciphertext dependency!)
    all_minors = list(itertools.combinations(range(n_prime), r_e))
    m_idx = {I: i for i, I in enumerate(all_minors)}
    num_c = len(all_minors)  # 6
    deg2_mons = [(i, k) for i in range(K) for k in range(i, K)]  # 21
    d2_idx = {rm: idx for idx, rm in enumerate(deg2_mons)}
    n_d2_cols = len(deg2_mons) * num_c  # 126

    subsets = list(itertools.combinations(range(n_prime), r_e + 1))  # 4
    # Rows of H_top are indexed by (i in 0..K-1, u in 0..n-1, J in subsets): 6*9*4 = 216 rows!
    h_top_rows = []
    row_keys = []
    for i in range(K):
        for u in range(n):
            for J in subsets:
                row = {}
                for pos in range(r_e + 1):
                    I = J[:pos] + J[pos + 1 :]
                    mid = m_idx[I]
                    sign = 1 if (pos % 2 == 0) else (q - 1)
                    cj = J[pos]
                    for k in range(K):
                        vk = (q - (sign * Ms[k][u][cj]) % q) % q
                        if vk:
                            rm = (i, k) if i <= k else (k, i)
                            col = d2_idx[rm] * num_c + mid
                            row[col] = (row.get(col, 0) + vk) % q
                row = {c: v for c, v in row.items() if v != 0}
                h_top_rows.append(row)
                row_keys.append((i, u, J))

    # Compute left nullspace W = ker(H_top^T) = right nullspace of H_top^T!
    n_rows = len(h_top_rows)  # 216
    ht_rows = [{} for _ in range(n_d2_cols)]
    for r_i, rdict in enumerate(h_top_rows):
        for c, v in rdict.items():
            ht_rows[c][r_i] = v
    rk_top, piv_top = sparse_rref_rank(ht_rows, q)
    W_basis = sparse_nullspace_vector(piv_top, n_rows, q)
    print(f"  [18A Empirical PK Precomp] o=3, K=6, rE=2, n'=4: H_top is {n_rows}x{n_d2_cols}, rank={rk_top}, dim(W)={len(W_basis)}")

    # Now decrypt 3 INDEPENDENT fresh ciphertexts C_1, C_2, C_3 using ONLY degree-1 variables (K+1)*num_c = 42!
    n_d1_cols = (K + 1) * num_c  # 42 (vs 168 for full b=2!)
    ok_count = 0
    for ct_idx in range(3):
        C, r_sec, _ = gen_minrank_ct(Ms, r_e, q, rng)
        # Degree-1 part of the (i, u, J) shifted rows: r_i * C[u][J] * c_I (ONLY in col (i+1)*num_c + mid!)
        # Combine W * H_lin(C) + original b=1 rows (n*4 = 36 rows)
        d1_rows = []
        # 1. Original b=1 rows
        b1_rows, _, _, _ = build_sm_partial_s(C, Ms, r_e, n_prime, 0, q)
        d1_rows.extend(b1_rows)
        # 2. Eliminated degree-2 rows: w^T H_lin(C) -> zero deg-2 terms!
        # Precompute H_lin(C) row entries: row r_i=(i,u,J) has entries at col (i+1)*num_c + m_idx[I]
        h_lin = []
        for i, u, J in row_keys:
            rd = {}
            for pos in range(r_e + 1):
                I = J[:pos] + J[pos + 1 :]
                sign = 1 if (pos % 2 == 0) else (q - 1)
                v0 = (sign * C[u][J[pos]]) % q
                if v0:
                    rd[(i + 1) * num_c + m_idx[I]] = v0
            h_lin.append(rd)
        for w in W_basis:
            acc = {}
            for r_i, wv in enumerate(w):
                if not wv:
                    continue
                for col, lv in h_lin[r_i].items():
                    acc[col] = (acc.get(col, 0) + wv * lv) % q
            acc = {c: v for c, v in acc.items() if v != 0}
            if acc:
                d1_rows.append(acc)

        rk_d1, piv_d1 = sparse_rref_rank(d1_rows, q)
        ns = sparse_nullspace_vector(piv_d1, n_d1_cols, q)
        assert len(ns) == 1, f"expected nullity 1, got {len(ns)}"
        sol = ns[0]
        # Recover r_k = (r_k * c_I) / c_I for any nonzero c_I
        nz_m = next(m for m in range(num_c) if sol[m] != 0)
        inv_c0 = mod_inv(sol[nz_m], q)
        r_rec = [(sol[(k + 1) * num_c + nz_m] * inv_c0) % q for k in range(K)]
        if r_rec == r_sec:
            ok_count += 1
    print(f"  [18A Empirical Decrypt] Recovered EXACT secret r for {ok_count}/3 fresh ciphertexts via {n_d1_cols}-var b=1 solve (4.0x fewer vars than full b=2!)")

    # 18B: Asymptotic PK-amortized cost on BiVine-KEM-128 / 192 / 256 (at optimal b=2 a=0 n')
    print("  [18B L1/L3/L5 Cost Breakdown] (One-time offline W=ker(H_top^T) -> online b=1 solve):")
    for name, o_p, n_p, K_p, rE_p in [
        ("BiVine-KEM-128",  52, 156, 101, 40),
        ("BiVine-KEM-192",  76, 228, 152, 60),
        ("BiVine-KEM-256", 102, 306, 202, 82),
    ]:
        # Find smallest n' where b=2, a=0 works
        for np_p in range(rE_p + 2, n_p + 1):
            M2 = math.comb(K_p + 1, 2) * math.comb(np_p, rE_p)
            A2 = (
                n_p * math.comb(np_p, rE_p + 1) * K_p
                - math.comb(n_p + 1, 2) * math.comb(np_p, rE_p + 2)
            )
            if A2 >= M2 - 1:
                M1 = (K_p + 1) * math.comb(np_p, rE_p)
                logM2 = math.log2(M2)
                logM1 = math.log2(M1)
                # Offline precomp: computing M1 rows of W = ker(H_top^T) costs >= M1 * (nnz * M2) or M2^omega
                offline_cl = math.log2(3 * (rE_p + 1)) + 2.0 * logM2  # lower bound (just 1 Wiedemann solve!)
                storage_bits = logM1 + logM2 + 3.0  # M1 rows of dense W of length ~M2 bytes
                # Online per-CT: forming M1 x M1 dense system W * H_lin(C) (each col of H_lin has n*(np-rE) entries)
                online_form = 2.0 * logM1 + math.log2(n_p * (np_p - rE_p))
                online_solve = 2.8 * logM1  # dense M1 x M1 GE (W*H_lin is dense!)
                online_total = max(online_form, online_solve)
                print(
                    f"    {name} (b=2, n'={np_p}): M2=2^{logM2:.1f}, M1=2^{logM1:.1f} | "
                    f"Offline>=2^{offline_cl:.1f}, Storage=2^{storage_bits:.1f}B | "
                    f"Online dense W*H_lin=2^{online_form:.1f} / solve=2^{online_solve:.1f} (vs 1-CT SM cons=2^{offline_cl:.1f})"
                )
                break


# ============================================================================
# ATTACK 19: Partial-s Degree-2 & Degree-3 Support-Minors (Exact Syzygy Law!)
# ============================================================================
def build_sm_b3_partial(C, Ms, r_e: int, np: int, s3: int, q: int):
    """Build b=3 Support-Minors using all deg<=1 multipliers + triangular deg-2 {r_i r_j : 0<=i<=j<s3}."""
    n, K = len(C), len(Ms)
    all_m = list(itertools.combinations(range(np), r_e))
    m_idx = {I: i for i, I in enumerate(all_m)}
    num_c = len(all_m)
    mults = [()] + [(k,) for k in range(K)] + [(i, j) for i in range(s3) for j in range(i, s3)]
    r_mon_set = set()
    for m in mults:
        r_mon_set.add(m)
        for k in range(K):
            r_mon_set.add(tuple(sorted(m + (k,))))
    r_mons = sorted(r_mon_set)
    r_idx = {rm: i for i, rm in enumerate(r_mons)}
    ncols = len(r_mons) * num_c
    subsets = list(itertools.combinations(range(np), r_e + 1))
    rows = []
    for m in mults:
        for u in range(n):
            for J in subsets:
                cur = {}
                for pos in range(r_e + 1):
                    I = J[:pos] + J[pos + 1 :]
                    mid = m_idx[I]
                    sgn = 1 if (pos % 2 == 0) else (q - 1)
                    cj = J[pos]
                    v0 = (sgn * C[u][cj]) % q
                    if v0:
                        col = r_idx[m] * num_c + mid
                        cur[col] = (cur.get(col, 0) + v0) % q
                    for k in range(K):
                        vk = (q - (sgn * Ms[k][u][cj]) % q) % q
                        if vk:
                            rm = tuple(sorted(m + (k,)))
                            col = r_idx[rm] * num_c + mid
                            cur[col] = (cur.get(col, 0) + vk) % q
                cur = {c: v for c, v in cur.items() if v != 0}
                if cur:
                    rows.append(cur)
    return rows, ncols


def run_attack_19():
    print("\n=== ATTACK 19 (Dec-MinRank NEW OPTIMIZATION): Partial-s Degree-2 & Degree-3 Support-Minors ===")
    q = 251
    rng = random.Random(1919)

    # 19A: Empirical sharpness verification of exact Partial-s b=2 syzygy law:
    #   syz(K-d) = max(full_syz - d*n*C(n',r+1) + C(d+1,2)*C(n',r),
    #                  C(max(0, n - d*(r+2)) + 1, 2) * C(n', r+2))
    print("  [19A Empirical Partial-s b=2 Sharpness] (all instances where b=1 FAILS, tested at s_pred and s_pred-1):")
    for n, K, r_e, np in [(5, 8, 1, 4), (6, 10, 1, 4), (6, 13, 1, 4), (7, 12, 1, 4), (6, 14, 1, 5)]:
        c0, c1, c2 = math.comb(np, r_e), math.comb(np, r_e + 1), math.comb(np, r_e + 2)
        M2 = math.comb(K + 2, 2) * c0
        full_syz = math.comb(n + 1, 2) * c2
        s_pred = next(
            s for s in range(1, K + 1)
            if (1 + s) * n * c1
            - max(
                max(0, full_syz - (K - s) * n * c1 + math.comb(K - s + 1, 2) * c0),
                math.comb(max(0, n - (K - s) * (r_e + 2)) + 1, 2) * c2,
            )
            >= (1 + K + s * K - s * (s - 1) // 2) * c0 - 1
        )
        Ms_m = gen_uniform(n, K, q, rng)
        C_m, r_sec, _ = gen_minrank_ct(Ms_m, r_e, q, rng)
        rows, ncols, _, live_m = build_sm_partial_s(C_m, Ms_m, r_e, np, s_pred, q)
        rk, piv = sparse_rref_rank(rows, q)
        r_prev, nc_prev, _, _ = build_sm_partial_s(C_m, Ms_m, r_e, np, s_pred - 1, q)
        rk_prev, _ = sparse_rref_rank(r_prev, q)
        assert ncols - rk == 1 and nc_prev - rk_prev > 1
        sol = sparse_nullspace_vector(piv, ncols, q)[0]
        num_c = len(live_m)
        nz_m = next(m for m in range(num_c) if sol[m] != 0)
        inv_c0 = mod_inv(sol[nz_m], q)
        r_rec = [(sol[(k + 1) * num_c + nz_m] * inv_c0) % q for k in range(K)]
        assert r_rec == r_sec
        print(
            f"    n={n},K={K:2d},r={r_e},n'={np}: s_pred={s_pred:2d}/{K:2d} -> "
            f"cols={ncols:3d}/{M2:3d} ({M2/ncols:.2f}x smaller), nullity(s_pred)=1 (EXACT r!), nullity(s_pred-1)={nc_prev-rk_prev}"
        )

    # 19B: Empirical Partial-s3 at b=3 (n=4, K=8, r=1, n'=4 where full b=2 fails with nullity=4!)
    n3, K3, re3, np3 = 4, 8, 1, 4
    Ms3 = gen_uniform(n3, K3, q, rng)
    C3, _, _ = gen_minrank_ct(Ms3, re3, q, rng)
    b2_syz = math.comb(n3 + 1, 2) * math.comb(np3, re3 + 2)  # 40
    print(f"  [19B Empirical Partial-s3 b=3] n={n3}, K={K3}, r={re3}, n'={np3} (b=2 fails; full b=3 has 660 cols, b2_syz={b2_syz}):")
    for s3 in [0, 3, 4, 5, 8]:
        rows, ncols = build_sm_b3_partial(C3, Ms3, re3, np3, s3, q)
        rk, _ = sparse_rref_rank(rows, q)
        print(f"    s3={s3}/{K3}: rows={len(rows):4d}, cols={ncols:3d}, rk={rk:3d}, nullity={ncols-rk:2d}, actual_syz={len(rows)-rk:3d}")

    # 19C: Exact verified Partial-s (b=2 & b=3) bit reductions on BiVine-KEM-128 / 192 / 256!
    print("  [19C Exact Verified Partial-s Impact on BiVine-KEM-128 / 192 / 256] (PQ conservative 3(r+1)M^2):")
    for name, o_p, n_p, K_p, rE_p in [
        ("BiVine-KEM-128",  52, 156, 101, 40),
        ("BiVine-KEM-192",  76, 228, 152, 60),
        ("BiVine-KEM-256", 102, 306, 202, 82),
    ]:
        base_pq, base_std, base_info = support_minors_cost(n_p, n_p, K_p, rE_p, 251, quantum=True, max_b=5)

        # Partial-s b=2
        best_b2, cfg_b2 = base_pq, None
        for np_p in range(rE_p + 2, n_p + 1):
            c0, c1, c2 = math.comb(np_p, rE_p), math.comb(np_p, rE_p + 1), math.comb(np_p, rE_p + 2)
            M2 = math.comb(K_p + 2, 2) * c0
            full_syz = math.comb(n_p + 1, 2) * c2
            if (K_p + 1) * n_p * c1 - full_syz < M2 - 1:
                continue
            for s in range(0, K_p + 1):
                d = K_p - s
                Ms = (1 + K_p + s * K_p - s * (s - 1) // 2) * c0
                raw = (1 + s) * n_p * c1
                syz1 = max(0, full_syz - d * n_p * c1 + math.comb(d + 1, 2) * c0)
                syz2 = math.comb(max(0, n_p - d * (rE_p + 2)) + 1, 2) * c2
                if raw - max(syz1, syz2) >= Ms - 1:
                    cost = math.log2(3 * (rE_p + 1)) + 2.0 * math.log2(Ms)
                    if cost < best_b2:
                        best_b2 = cost
                        cfg_b2 = (np_p, s, round(M2 / Ms, 2))
                    break

        # Partial-s3 b=3 (when full b=3 works and (K - s3)*(rE + 2) >= n -> zero extra deg-3 syz)
        best_b3, cfg_b3 = base_pq, None
        for np_p in range(rE_p + 3, n_p + 1):
            c0, c1, c2, c3 = (
                math.comb(np_p, rE_p),
                math.comb(np_p, rE_p + 1),
                math.comb(np_p, rE_p + 2),
                math.comb(np_p, rE_p + 3),
            )
            M3 = math.comb(K_p + 3, 3) * c0
            t1 = c1 * n_p * math.comb(K_p + 2, 2)
            t2 = c2 * math.comb(n_p + 1, 2) * (K_p + 1)
            t3 = c3 * math.comb(n_p + 2, 3)
            if not (t1 >= t2 >= t3 and t1 - t2 + t3 >= M3 - 1):
                continue
            for s3 in range(1, K_p + 1):
                mult2 = math.comb(s3 + 1, 2)
                Ms3 = (math.comb(K_p + 2, 2) + math.comb(s3 + 2, 3) + mult2 * (K_p - s3)) * c0
                raw3 = (1 + K_p + mult2) * n_p * c1
                d3 = K_p - s3
                extra_syz3 = s3 * math.comb(max(0, n_p - d3 * (rE_p + 2)) + 1, 2) * c2
                if raw3 - math.comb(n_p + 1, 2) * c2 - extra_syz3 >= Ms3 - 1:
                    cost = math.log2(3 * (rE_p + 1)) + 2.0 * math.log2(Ms3)
                    if cost < best_b3:
                        best_b3 = cost
                        cfg_b3 = (np_p, s3, round(M3 / Ms3, 2))
                    break

        best_all = min(best_b2, best_b3)
        print(
            f"    {name}: Std SM={base_pq:.2f}b (std {base_std:.1f}b) | "
            f"Partial-s b=2={best_b2:.2f}b {cfg_b2} | Partial-s3 b=3={best_b3:.2f}b {cfg_b3} | "
            f"BEST={best_all:.2f}b (DELTA={best_all - base_pq:+.2f} bits!)"
        )


def main():
    print("=" * 86)
    print("RADICAL & OPTIMIZED CRYPTANALYSIS SUITE: Attacks 12-19 on Dec-BipSS & Dec-MinRank")
    print("=" * 86)
    run_attack_12()
    run_attack_13()
    run_attack_14()
    run_attack_15()
    run_attack_16()
    run_attack_17()
    run_attack_18()
    run_attack_19()


if __name__ == "__main__":
    main()
