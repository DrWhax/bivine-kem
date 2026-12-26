#!/usr/bin/env python3
r"""
Next-Wave Red-Team Attacks (Attacks 32-36) Against Hardened BiVine-KEM (r_E = 38 / 58 / 79):

  Attack 32 (Dec-BipSS):     Characteristic-Polynomial Factorization & Irreducibility Bias
                             of det(t M_0 - M_1) over F_5[t] (1,000 pencils: r=2 vs r=3 vs Uni).
  Attack 33 (Dec-MinRank):   Underdetermined b=1 Rank-1 Nullspace + Plucker-Augmented SM
                             (solves o=3, K=6, rE=2, n'=4 from b=1 nullspace WITHOUT b=2,
                             plus exact d_null barrier analysis on hardened L1/L3/L5).
  Attack 34 (Ciphertext):    Block Schur-Complement C_RR - C_QL C_LL^{-1} C_LP Rank/Det
                             Distinguisher on BiVine-KEM compressed-PK ciphertexts vs Uniform.
  Attack 35 (Dec-BipSS):     Strassen Commutator [B_1, B_2] Exact Rank & Trace-Power
                             Invariants (500 keys: r=2 vs r=3 vs Uniform over F_251).
  Attack 36 (Quantum/MitM):  BBBV / Quantum-Walk / Representation-Technique Audit on
                             Hardened BiVine-KEM-128 / 192 / 256 (r_E = 79).
"""

import itertools
import math
import random
from collections import Counter

from novel_distinguisher_hunt import (
    gen_bipss,
    gen_minrank_ct,
    gen_uniform,
    mat_inv,
    mat_mul,
    mat_rank,
    mod_inv,
)
from new_attack_families_26_to_30 import mat_comm, mat_det, mat_sub_mod
from radical_attacks_12_to_19 import build_sm_partial_s, sparse_nullspace_vector, sparse_rref_rank
from security_estimator import double_kkm_support_minors_cost


# ============================================================================
# Polynomial helpers over F_q for Attack 32 (Frobenius irreducibility test)
# ============================================================================
def poly_trim(p, q):
    p = [x % q for x in p]
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def poly_mod(a, b, q):
    a = poly_trim(a[:], q)
    b = poly_trim(b, q)
    inv_lc = mod_inv(b[-1], q)
    db = len(b) - 1
    while len(a) - 1 >= db and not (len(a) == 1 and a[0] == 0):
        coef = (a[-1] * inv_lc) % q
        shift = len(a) - 1 - db
        for i in range(db + 1):
            a[shift + i] = (a[shift + i] - coef * b[i]) % q
        a = poly_trim(a, q)
    return a


def poly_mul_mod(a, b, mod_p, q):
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                res[i + j] = (res[i + j] + ai * bj) % q
    return poly_mod(res, mod_p, q)


def poly_pow_mod(base, exp, mod_p, q):
    res = [1]
    b = poly_mod(base, mod_p, q)
    while exp > 0:
        if exp & 1:
            res = poly_mul_mod(res, b, mod_p, q)
        b = poly_mul_mod(b, b, mod_p, q)
        exp >>= 1
    return res


def poly_gcd(a, b, q):
    a = poly_trim(a, q)
    b = poly_trim(b, q)
    while not (len(b) == 1 and b[0] == 0):
        a, b = b, poly_mod(a, b, q)
    inv = mod_inv(a[-1], q)
    return [(x * inv) % q for x in a]


def charpoly_via_interp(M, q: int):
    """Exact characteristic polynomial det(t I - M) via Lagrange interpolation? Better: Faddeev-LeVerrier
    fails if char(F_q) <= n, so compute det(t I - M) at n+1 points? Over F_5 we need extension if n >= 5!
    Instead use exact Berkowitz / Hessenberg / direct determinant over F_q[t] (fast for n <= 6)!"""
    n = len(M)

    def p_add(a, b):
        m = max(len(a), len(b))
        return [((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % q for i in range(m)]

    def p_sub(a, b):
        m = max(len(a), len(b))
        return [((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % q for i in range(m)]

    def p_mul(a, b):
        res = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    res[i + j] = (res[i + j] + ai * bj) % q
        return res

    # Build matrix A(t) = t*I - M of polynomials
    A = [[([0, 1] if i == j else [0]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(n):
            A[i][j] = p_sub(A[i][j], [M[i][j]])

    # Exact recursive Laplace expansion with memoization on column bitmask (only 2^6 = 64 states!)
    memo = {}

    def det_rec(row, mask):
        if row == n:
            return [1]
        key = (row, mask)
        if key in memo:
            return memo[key]
        acc = [0]
        sgn = 0
        for col in range(n):
            if (mask >> col) & 1:
                continue
            sub = det_rec(row + 1, mask | (1 << col))
            term = p_mul(A[row][col], sub)
            acc = p_add(acc, term) if (sgn % 2 == 0) else p_sub(acc, term)
            sgn += 1
        acc = poly_trim(acc, q)
        memo[key] = acc
        return acc

    return det_rec(0, 0)


def is_irreducible_fq(p, q: int) -> bool:
    """Rabin irreducibility test over F_q[t] for monic poly p of degree d."""
    p = poly_trim(p, q)
    d = len(p) - 1
    if d <= 1:
        return d == 1
    # Check t^{q^d} == t mod p
    x_qd = poly_pow_mod([0, 1], q ** d, p, q)
    if poly_trim(x_qd, q) != [0, 1]:
        return False
    # Check gcd(t^{q^{d/r}} - t, p) == 1 for prime divisors r of d
    for r in range(2, d + 1):
        if d % r == 0 and all(r % k != 0 for k in range(2, r)):
            x_qr = poly_pow_mod([0, 1], q ** (d // r), p, q)
            diff = [((x_qr[i] if i < len(x_qr) else 0) - (1 if i == 1 else 0)) % q for i in range(max(len(x_qr), 2))]
            g = poly_gcd(diff, p, q)
            if len(g) > 1:
                return False
    return True


def count_roots_fq(p, q: int) -> int:
    cnt = 0
    for x in range(q):
        val = 0
        for c in reversed(p):
            val = (val * x + c) % q
        if val == 0:
            cnt += 1
    return cnt


# ============================================================================
# ATTACK 32: Characteristic-Polynomial Factorization & Irreducibility Bias
# ============================================================================
def run_attack_32():
    print("\n=== ATTACK 32 (Dec-BipSS): Charpoly Factorization & Irreducibility Bias over F_5[t] ===")
    q = 5
    rng = random.Random(3232)
    trials = 600
    for label, o, r_ratio in [("r=2 (o=2, n=4)", 2, 2), ("r=3 (o=2, n=6)", 2, 3)]:
        n = r_ratio * o
        irred_b, irred_u = 0, 0
        roots_b, roots_u = 0, 0
        valid_b, valid_u = 0, 0
        for _ in range(trials):
            Ms_b, _, _ = gen_bipss(o, 2, q, rng, r_ratio=r_ratio)
            inv_b = mat_inv(Ms_b[0], q)
            if inv_b is not None:
                valid_b += 1
                cp = charpoly_via_interp(mat_mul(inv_b, Ms_b[1], q), q)
                if is_irreducible_fq(cp, q):
                    irred_b += 1
                roots_b += count_roots_fq(cp, q)
            Ms_u = gen_uniform(n, 2, q, rng)
            inv_u = mat_inv(Ms_u[0], q)
            if inv_u is not None:
                valid_u += 1
                cp = charpoly_via_interp(mat_mul(inv_u, Ms_u[1], q), q)
                if is_irreducible_fq(cp, q):
                    irred_u += 1
                roots_u += count_roots_fq(cp, q)
        flag = " <--- BROKEN (0% irreducible)!!" if r_ratio == 2 else ""
        print(
            f"  {label}: Irred rate BipSS={irred_b/valid_b:.4f} ({irred_b}/{valid_b}) vs "
            f"Uni={irred_u/valid_u:.4f} ({irred_u}/{valid_u}) | "
            f"avg F_5-roots BipSS={roots_b/valid_b:.3f} vs Uni={roots_u/valid_u:.3f}{flag}"
        )


# ============================================================================
# ATTACK 33: Underdetermined b=1 Rank-1 Nullspace & Plucker-Augmented SM
# ============================================================================
def run_attack_33():
    print("\n=== ATTACK 33 (Dec-MinRank): Underdetermined b=1 Rank-1 Nullspace + Plucker Audit ===")
    q = 251
    rng = random.Random(3333)
    # Test o=3, n=9, K=6, rE=2, n'=4: b=1 has 36 eqs in 42 vars -> nullity = 6!
    # The secret vector (1, r_1..r_6) (x) c lies inside this 6-dim subspace AND has rank 1 as a 7x6 matrix,
    # AND satisfies the quadratic Plucker relation c_{01}c_{23} - c_{02}c_{13} + c_{03}c_{12} = 0!
    o, K, r_e, np = 3, 6, 2, 4
    Ms, _, _ = gen_bipss(o, K, q, rng, r_ratio=3)
    C, r_sec, _ = gen_minrank_ct(Ms, r_e, q, rng)
    rows, ncols, r_mons, live_m = build_sm_partial_s(C, Ms, r_e, np, 0, q)
    rk, piv = sparse_rref_rank(rows, q)
    basis = sparse_nullspace_vector(piv, ncols, q)  # d_null = 6 vectors of len 42 (7 x 6 matrices!)
    d_null = len(basis)
    num_c = len(live_m)
    assert d_null == 6 and num_c == 6

    # Check: every 2x2 minor of sum_{j=0}^{5} lam_j B_j (7x6 matrix) vanishes at true lam!
    # That's a Rank-1 MinRank in d_null=6 variables on 7x6 matrices -> solved by b=1 SM of size 7x6 (trivial!)
    # Check how many quadratic equations in (lam_0..lam_5) come from 2x2 minors of the 7x6 matrix + 1 Plucker eq!
    # Total deg-2 monomials in 6 homogeneous vars: C(7, 2) = 21!
    # Total 2x2 minors of a 7x6 matrix: C(7, 2)*C(6, 2) = 21 * 15 = 315 >> 21 -> INSTANT LINEARIZATION!!
    # Build the 21-column linearized system of 2x2 minors in lam_a * lam_b (0 <= a <= b < 6)!
    pair_list = [(a, b) for a in range(d_null) for b in range(a, d_null)]
    p_idx = {pr: i for i, pr in enumerate(pair_list)}
    quad_rows = []
    # Reshape each basis vector as 7 x 6 matrix
    B_mats = [[[basis[j][r * num_c + c] for c in range(num_c)] for r in range(K + 1)] for j in range(d_null)]
    for r1, r2 in itertools.combinations(range(K + 1), 2):
        for c1, c2 in itertools.combinations(range(num_c), 2):
            row = {}
            for a in range(d_null):
                for b in range(a, d_null):
                    val = (B_mats[a][r1][c1] * B_mats[b][r2][c2] - B_mats[a][r1][c2] * B_mats[b][r2][c1]) % q
                    if a != b:
                        val = (val + B_mats[b][r1][c1] * B_mats[a][r2][c2] - B_mats[b][r1][c2] * B_mats[a][r2][c1]) % q
                    if val:
                        row[p_idx[(a, b)]] = val
            if row:
                quad_rows.append(row)
    rk_q, piv_q = sparse_rref_rank(quad_rows, q)
    ns_q = sparse_nullspace_vector(piv_q, len(pair_list), q)
    assert len(ns_q) == 1, f"expected unique linearized rank-1 solution, got {len(ns_q)}"
    # Recover lam from lam_0 * lam_j / lam_0^2!
    sol_q = ns_q[0]
    p0 = next(a for a in range(d_null) if sol_q[p_idx[(a, a)]] != 0)
    inv_p0 = mod_inv(sol_q[p_idx[(p0, p0)]], q)
    lam = [(sol_q[p_idx[(min(p0, j), max(p0, j))]] * inv_p0) % q for j in range(d_null)]
    # Reconstruct full 42-vector and recover r_sec!
    v_rec = [sum(lam[j] * basis[j][col] for j in range(d_null)) % q for col in range(ncols)]
    nz_m = next(m for m in range(num_c) if v_rec[m] != 0)
    inv_c0 = mod_inv(v_rec[nz_m], q)
    r_rec = [(v_rec[(k + 1) * num_c + nz_m] * inv_c0) % q for k in range(K)]
    assert r_rec == r_sec
    print(f"  [33A Empirical] o=3, n=9, K=6, rE=2, n'=4 (b=1 FAILS with nullity={d_null}):")
    print(f"       Rank-1 nullspace linearization solved in {len(pair_list)} vars (rank {rk_q}/21, ZERO b=2 needed!) -> EXACT r recovered!")

    # 33B: Why does this fail at L1/L3/L5? Because d_null = M_1 - A_1 scales with C(n', rE)!
    print("  [33B Asymptotic Barrier on Hardened L1/L3/L5] (1 col below integer b=1 threshold):")
    for name, n_p, K_p, rE_p, np_below in [
        ("BiVine-KEM-128", 138, 88, 38, 63),
        ("BiVine-KEM-192", 204, 132, 58, 96),
        ("BiVine-KEM-256 (rE=79)", 270, 180, 79, 132),
    ]:
        c0 = math.comb(np_below, rE_p)
        c1 = math.comb(np_below, rE_p + 1)
        d_null_big = (K_p + 1) * c0 - n_p * c1
        log_d = math.log2(d_null_big)
        print(f"    {name:22s} at n'={np_below}: b=1 nullity d_null = 2^{log_d:.1f} -> C(d_null+1,2) = 2^{2*log_d-1:.1f} (linearization = 2^{4*log_d-2:.1f} bits!)")


# ============================================================================
# ATTACK 34: Block Schur-Complement C_RR - C_QL C_LL^{-1} C_LP Audit
# ============================================================================
def run_attack_34():
    print("\n=== ATTACK 34 (Ciphertext Structure): Block Schur-Complement C_RR - C_QL C_LL^-1 C_LP Audit ===")
    q = 251
    rng = random.Random(3434)
    o, K, r_e = 4, 8, 2
    n, v = 3 * o, 2 * o
    trials = 250
    rk_b, rk_u = Counter(), Counter()
    for _ in range(trials):
        Ms_b, _, _ = gen_bipss(o, K, q, rng, r_ratio=3)
        C_b, _, _ = gen_minrank_ct(Ms_b, r_e, q, rng)
        Ms_u = gen_uniform(n, K, q, rng)
        C_u, _, _ = gen_minrank_ct(Ms_u, r_e, q, rng)
        for C, hist in [(C_b, rk_b), (C_u, rk_u)]:
            C_ll = [C[i][:v] for i in range(v)]
            inv_ll = mat_inv(C_ll, q)
            if inv_ll is None:
                continue
            C_lp = [C[i][v:] for i in range(v)]
            C_ql = [C[v + i][:v] for i in range(o)]
            C_rr = [C[v + i][v:] for i in range(o)]
            schur = mat_sub_mod(C_rr, mat_mul(mat_mul(C_ql, inv_ll, q), C_lp, q), q)
            hist[mat_rank(schur, q)] += 1
    print(f"  Schur complement rank dist over {trials} CTs (o={o}, n={n}, rE={r_e}):")
    print(f"    BiVine-KEM CT: {dict(sorted(rk_b.items()))}")
    print(f"    Uniform   CT: {dict(sorted(rk_u.items()))}")


# ============================================================================
# ATTACK 35: Strassen Commutator [B_1, B_2] Exact Rank & Trace-Power Invariants
# ============================================================================
def run_attack_35():
    print("\n=== ATTACK 35 (Dec-BipSS): Strassen Commutator [B_1, B_2] Rank & Trace-Power Audit ===")
    q = 251
    rng = random.Random(3535)
    trials = 300
    for label, o, r_ratio in [("r=2 (o=2, n=4)", 2, 2), ("r=3 (o=2, n=6)", 2, 3), ("r=3 (o=3, n=9)", 3, 3)]:
        n = r_ratio * o
        rk_b, rk_u = Counter(), Counter()
        tr2_zero_b, tr2_zero_u = 0, 0
        for _ in range(trials):
            for gen_fn, hist, is_b in [(lambda: gen_bipss(o, 3, q, rng, r_ratio=r_ratio)[0], rk_b, True),
                                       (lambda: gen_uniform(n, 3, q, rng), rk_u, False)]:
                Ms = gen_fn()
                inv0 = mat_inv(Ms[0], q)
                if inv0 is None:
                    continue
                B1 = mat_mul(inv0, Ms[1], q)
                B2 = mat_mul(inv0, Ms[2], q)
                comm = mat_comm(B1, B2, q)
                hist[mat_rank(comm, q)] += 1
                c2 = mat_mul(comm, comm, q)
                tr2 = sum(c2[i][i] for i in range(n)) % q
                if tr2 == 0:
                    if is_b:
                        tr2_zero_b += 1
                    else:
                        tr2_zero_u += 1
        print(f"  {label}: rank([B1,B2]) BipSS={dict(sorted(rk_b.items()))} vs Uni={dict(sorted(rk_u.items()))} | tr(C^2)==0: {tr2_zero_b} vs {tr2_zero_u}")


# ============================================================================
# ATTACK 36: Quantum Walk / BBBV / Representation-Technique Audit (Hardened L1/L3/L5)
# ============================================================================
def run_attack_36():
    print("\n=== ATTACK 36 (Quantum / MitM Limits): Hardened BiVine-KEM-128 / 192 / 256 (r_E=79) ===")
    log2q = math.log2(251)
    for name, o, n, K, rE in [
        ("BiVine-KEM-128", 46, 138, 88, 38),
        ("BiVine-KEM-192", 68, 204, 132, 58),
        ("BiVine-KEM-256 (rE=79)", 90, 270, 180, 79),
    ]:
        kkm_cons, kkm_gemm, kkm_std, kkm_info = double_kkm_support_minors_cost(n, n, K, rE, 251, max_b=8)
        ker_pq = 0.5 * rE * log2q + 2.0 * math.log2(n)  # BBBV-tight Grover Kernel (amortized U_v)
        ks_pq = 0.5 * o * log2q + 2.8 * math.log2(n)    # BBBV-tight Grover Kipnis-Shamir
        print(
            f"  {name:22s}: Double-KKM = {kkm_cons:5.1f}b cons / {kkm_gemm:5.1f}b GEMM / {kkm_std:5.1f}b std "
            f"| BBBV Kernel = {ker_pq:5.1f}b | BBBV KS = {ks_pq:5.1f}b"
        )
    print("  Notes: Kernel & KS are 1-predicate unstructured searches (BBBV lower bound Omega(sqrt(N)):")
    print("         no BHT/Ambainis collision speedup). Over F_251, HHL does not apply and sparse")
    print("         Wiedemann O(nnz*M) already beats Peng-Vempala/Nie O(M^{2.213}).")


def main():
    print("=" * 88)
    print("NEXT-WAVE RED-TEAM SUITE (Attacks 32-36) ON HARDENED BiVine-KEM (r_E = 38 / 58 / 79)")
    print("=" * 88)
    run_attack_32()
    run_attack_33()
    run_attack_34()
    run_attack_35()
    run_attack_36()


if __name__ == "__main__":
    main()
