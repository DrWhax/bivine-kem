#!/usr/bin/env python3
"""Condition 2 of the F_256 evaluation: the structural cryptanalysis, re-run over GF(2^8).

analysis/f256_evaluation.md, Section 7, condition 2 asks for four experiments to be repeated over
F_256 with a field abstraction. Each one is a field-generic port of the F_251 original, run over
the original field as a control and over GF(2^8) = F_2[x]/(0x11B). Where the original used a small
odd field to amplify a q^-1 bias, the port adds the characteristic-2 field of about the same size.

  E1  ADV-1   Support Minors Macaulay ranks at b = 1, 2, 3: BiVine against uniform keys
              (advanced_cryptanalysis.test_b3_support_minors_parity, extended to b = 1, 2 and a
              second instance).
  E2  D1-D4   Decision distinguishers on Z_bip against uniform (novel_attacks_1_to_4.run_avenue_1):
              D1 factor pattern of chi(M0^-1 M1), D2 pencil singularity, D3 trace moment,
              D4 associative closure of the W_i = M0^-1 M_i.
  E3  KS r=2  Kipnis-Shamir invariant-subspace key recovery at n = 2o
              (challenge_breaker.kipnis_shamir_bipartite_break), plus the n = 3o control.
  E4  3A      Multi-ciphertext compound-matrix key recovery without the public key
              (novel_attacks_1_to_4.run_avenue_3, part 3A), plus an n = 3o instance.

What counts as a deviation: a quantity that is equal for BiVine and uniform keys over F_251 but
differs over GF(2^8) (E1, E2), or an attack whose outcome (success, rank, kernel dimension)
changes between the fields (E3, E4). Characteristic 2 changes signs (-1 = 1), so alternating and
symmetric forms coincide and squaring is linear: those are the places a deviation would come from.

Run: python3 analysis/f256/structural.py [--quick]   (about 30 seconds; --quick about 5)
     python3 analysis/f256/structural.py --d2-scaling 20000   (the n = 2o + 1 pencil bias, about 50 seconds)
Exit status 0 means every assertion held: no characteristic-2 deviation was found.
"""

from __future__ import annotations

import itertools
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fields import (GF, charpoly_via_krylov, det, eval_poly_mat, is_irred_and_root_count,  # noqa: E402
                    mat_inv, mat_mul, mat_T, mat_vec, poly_factor, poly_mul, rank_np,
                    rref_and_nullspace)

QUICK = "--quick" in sys.argv


# =============================================================================
# Instances (generic over the field)
# =============================================================================

def rand_mat(F, rng, m, n):
    return [[F.rand(rng) for _ in range(n)] for _ in range(m)]


def gen_key(F, rng, o, n, K):
    """Bipartite OV key as in challenge_breaker.generate_bivine_instance.

    O_L = [S_L; I], O_R = [S_R; I] and M_i = [[L, P], [Q, R]] with
    R = -((S_L^T L + Q) S_R + S_L^T P), so that O_L^T M_i O_R = 0.
    """
    v = n - o
    S_L, S_R = rand_mat(F, rng, v, o), rand_mat(F, rng, v, o)
    eye = [[1 if i == j else 0 for j in range(o)] for i in range(o)]
    O_L, O_R = S_L + eye, S_R + eye
    SL_T = mat_T(S_L)
    Ms = []
    for _ in range(K):
        L, P, Q = rand_mat(F, rng, v, v), rand_mat(F, rng, v, o), rand_mat(F, rng, o, v)
        SL_L = mat_mul(F, SL_T, L)
        A = [[F.add(SL_L[i][j], Q[i][j]) for j in range(v)] for i in range(o)]
        t1, t2 = mat_mul(F, A, S_R), mat_mul(F, SL_T, P)
        R = [[F.neg(F.add(t1[i][j], t2[i][j])) for j in range(o)] for i in range(o)]
        Ms.append([L[i] + P[i] for i in range(v)] + [Q[i] + R[i] for i in range(o)])
    chk = mat_mul(F, mat_mul(F, mat_T(O_L), Ms[0]), O_R)
    assert all(x == 0 for row in chk for x in row), "O_L^T M_0 O_R != 0"
    return O_L, O_R, Ms


def uniform_key(F, rng, n, K):
    return [rand_mat(F, rng, n, n) for _ in range(K)]


def encrypt(F, rng, Ms, n, r_E):
    """C = sum r_i M_i + U V^T with r nonzero and U, V uniform n x r_E."""
    K = len(Ms)
    r = [F.rand(rng) for _ in range(K)]
    while not any(r):
        r = [F.rand(rng) for _ in range(K)]
    U, V = rand_mat(F, rng, n, r_E), rand_mat(F, rng, n, r_E)
    C = mat_mul(F, U, mat_T(V))
    for k in range(K):
        if r[k]:
            mul = F.MUL[r[k]] if F.is_binary else None
            Mk = Ms[k]
            for i in range(n):
                Ci, Mi = C[i], Mk[i]
                for j in range(n):
                    Ci[j] = F.add(Ci[j], mul[Mi[j]] if mul else F.mul(r[k], Mi[j]))
    return C


def subspace_equal(F, A_cols, B_rows, dim, n):
    """Do the column space of A (n x dim) and the row span of B (dim vectors) coincide?"""
    rk, _, _ = rref_and_nullspace(F, mat_T(A_cols) + B_rows, n)
    return rk == dim


FIELDS_MAIN = [GF(251), GF(256)]


# =============================================================================
# E1: Support Minors Macaulay ranks at b = 1, 2, 3 (ADV-1)
# =============================================================================

def sm_rank(F, Ms, C, n_rows, n_prime, r_E, b):
    """Rank of the degree-b Support Minors Macaulay matrix of (C - sum x_k M_k) on columns [n'].

    Unknowns: monomials of degree b in x_0..x_K (x_0 multiplies C) times the C(n', r_E) maximal
    minors c_T of the r_E-dimensional row space. One row per (r_E+1)-subset S of the n'
    columns, matrix row ri and degree-(b-1) multiplier monomial, as in ADV-1.
    """
    K = len(Ms)
    allM = [C] + [[[F.neg(x) for x in row] for row in M] for M in Ms]
    subs = list(itertools.combinations(range(n_prime), r_E))
    idx_map = {s: i for i, s in enumerate(subs)}
    nm = len(subs)
    monos = list(itertools.combinations_with_replacement(range(K + 1), b))
    mono_map = {m: i for i, m in enumerate(monos)}
    mults = list(itertools.combinations_with_replacement(range(K + 1), b - 1))
    nc = len(monos) * nm
    minus_one = F.neg(1)
    rows = []
    for S in itertools.combinations(range(n_prime), r_E + 1):
        terms = [(S[p], idx_map[S[:p] + S[p + 1:]], 1 if p % 2 == 0 else minus_one)
                 for p in range(len(S))]
        for ri in range(n_rows):
            for mu in mults:
                row = [0] * nc
                for k in range(K + 1):
                    Mk_row = allM[k][ri]
                    base = mono_map[tuple(sorted(mu + (k,)))] * nm
                    for cj, mi, sgn in terms:
                        val = F.mul(Mk_row[cj], sgn)
                        if val:
                            row[base + mi] = F.add(row[base + mi], val)
                rows.append(row)
    return rank_np(F, rows), len(rows), nc


def run_e1():
    print("=" * 100)
    print("E1 (ADV-1): Support Minors Macaulay ranks, BiVine against uniform keys, b = 1, 2, 3")
    print("=" * 100)
    # (o, n, K, r_E, n' values, b values). The first instance is ADV-1's; the second has v = K.
    cases = [(2, 6, 4, 1, [3, 4], [1, 2, 3]),
             (3, 9, 6, 1, [3, 4] if QUICK else [3, 4, 5], [1, 2, 3])]
    samples = 2 if QUICK else 3
    fields = FIELDS_MAIN + ([] if QUICK else [GF(16)])
    table = {}
    for o, n, K, r_E, nps, bs in cases:
        for F in fields:
            rng = random.Random(7100 + 31 * o + F.q)
            for n_prime in nps:
                for b in bs:
                    bk, uk = [], []
                    for _ in range(samples):
                        _, _, Ms = gen_key(F, rng, o, n, K)
                        C = encrypt(F, rng, Ms, n, r_E)
                        rk_b, nr, nc = sm_rank(F, Ms, C, n, n_prime, r_E, b)
                        Mu = uniform_key(F, rng, n, K)
                        Cu = encrypt(F, rng, Mu, n, r_E)
                        rk_u, _, _ = sm_rank(F, Mu, Cu, n, n_prime, r_E, b)
                        bk.append(rk_b)
                        uk.append(rk_u)
                    table[(o, n, n_prime, b, F.q)] = (bk, uk, nr, nc)
                    print(f"  o={o} n={n} K={K} rE={r_E} n'={n_prime} b={b} {F.name:9s} "
                          f"rows={nr:5d} cols={nc:4d} | BiVine ranks={bk} uniform={uk}")
                    assert bk == uk, f"BiVine and uniform ranks differ over {F.name}"
    # Cross-field: a characteristic-2 deviation would show as a different generic rank.
    for (o, n, n_prime, b, q), (bk, _, _, _) in table.items():
        if q != 251:
            ref = table[(o, n, n_prime, b, 251)][0]
            assert set(bk) == set(ref), f"rank over GF({q}) {bk} != GF(251) {ref} at o={o} n'={n_prime} b={b}"
    print("  -> BiVine = uniform in every field, and the ranks over GF(256) (and GF(16)) equal those over GF(251).")


# =============================================================================
# E2: decision distinguishers D1-D4
# =============================================================================

def zstat(pa, pb, N):
    se = math.sqrt(max(1e-12, (pa * (1 - pa) + pb * (1 - pb)) / N))
    return (pa - pb) / se


def chi2_crit99(df):
    """Wilson-Hilferty approximation of the 99% point of chi^2(df)."""
    z = 2.3263
    return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3


def run_d1():
    print("\n[D1] Factor pattern of chi(M0^-1 M1): Pr[irreducible] and mean root count")
    N = 120 if QUICK else 300
    results = {}
    for F in [GF(31), GF(32), GF(251), GF(256)]:
        for o, n in [(4, 8), (4, 10), (4, 12)]:
            K = max(3, n - o)
            rng = random.Random(8100 + F.q * 7 + n)
            bi = ui = br = ur = 0
            for _ in range(N):
                for kind in ("bip", "uni"):
                    Ms = gen_key(F, rng, o, n, 2)[2] if kind == "bip" else uniform_key(F, rng, n, 2)
                    inv0 = mat_inv(F, Ms[0])
                    if inv0 is None:
                        continue
                    try:
                        chi = charpoly_via_krylov(F, mat_mul(F, inv0, Ms[1]), rng)
                    except RuntimeError:
                        continue
                    irred, rc = is_irred_and_root_count(F, chi)
                    if kind == "bip":
                        bi += irred
                        br += rc
                    else:
                        ui += irred
                        ur += rc
            z = zstat(bi / N, ui / N, N)
            results[(F.q, n)] = z
            tag = "distinguishes" if abs(z) > 3.5 else "indistinguishable"
            print(f"  {F.name:9s} o={o} n={n:2d} | irred BiVine={bi / N:.3f} uniform={ui / N:.3f} (z={z:+6.2f}) "
                  f"| roots BiVine={br / N:.2f} uniform={ur / N:.2f} | {tag}")
    # At n = 2o, chi always has the degree-o factor (the KS invariant subspace): BiVine is never
    # irreducible, in either characteristic. At n > 2o it must not distinguish in either.
    for F_q in (31, 32, 251, 256):
        for n in (10, 12):
            assert abs(results[(F_q, n)]) < 3.5, f"D1 distinguishes at q={F_q}, n={n}"


def mean_var(xs):
    m = sum(xs) / len(xs)
    return m, sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)


# D2 compares each characteristic-2 field with the odd fields around it: at q this small a
# bias of order 1/q can be real in every characteristic (a forced zero block raises
# Pr[det = 0]), so the test is whether characteristic 2 sits where its odd neighbours put it.
D2_NEIGHBOURS = {4: (3, 5), 8: (7, 11), 16: (13, 17)}


def run_d2():
    print("\n[D2] Pencil singularity: number of lam in F_q with rank(M0 + lam M1) <= n-1 (and <= n-2), per sample")
    N = 250 if QUICK else 2000
    stats = {}
    for F in [GF(q) for q in (3, 4, 5, 7, 8, 11, 13, 16, 17)]:
        for o, n in [(3, 6), (3, 7), (3, 9)]:
            rng = random.Random(8200 + F.q * 7 + n)
            cnt = {"b1": [], "b2": [], "u1": [], "u2": []}
            for _ in range(N):
                M0, M1 = gen_key(F, rng, o, n, 2)[2]
                U0, U1 = uniform_key(F, rng, n, 2)
                for key, (A0, A1) in (("b", (M0, M1)), ("u", (U0, U1))):
                    c1 = c2 = 0
                    for lam in F.elements():
                        A = [[F.add(A0[i][j], F.mul(lam, A1[i][j])) for j in range(n)] for i in range(n)]
                        rk = rref_and_nullspace(F, A, n)[0]
                        c1 += rk <= n - 1
                        c2 += rk <= n - 2
                    cnt[key + "1"].append(c1)
                    cnt[key + "2"].append(c2)
            row = {}
            for lvl in ("1", "2"):
                mb, vb = mean_var(cnt["b" + lvl])
                mu, vu = mean_var(cnt["u" + lvl])
                se = math.sqrt(max(1e-12, (vb + vu) / N))
                # Per-lam probabilities, bias and its standard error.
                row[lvl] = (mb / F.q, mu / F.q, (mb - mu) / F.q, se / F.q)
            stats[(F.q, n)] = row
            r1, r2 = row["1"], row["2"]
            print(f"  {F.name:9s} o={o} n={n} | corank>=1 BiVine={r1[0]:.4f} uniform={r1[1]:.4f} "
                  f"(bias {r1[2]:+.4f}, z={r1[2] / r1[3]:+6.2f}) | corank>=2 BiVine={r2[0]:.4f} "
                  f"uniform={r2[1]:.4f} (z={r2[2] / r2[3]:+5.2f})")
    return stats


def run_d2_scaling(N):
    """--d2-scaling N: the n = 2o + 1 pencil bias with N samples per field (about N/400 seconds).

    Each M_i maps the o-dim O_R into the (o+1)-dim O_L^perp. When that (o+1) x o block loses rank,
    which happens with probability about q^-2 in any field, M is singular. So the bias times q^2
    should be about the same constant in every field, characteristic 2 included.
    """
    print(f"\n[D2 scaling] n = 2o + 1 = 7, {N} samples per field: bias x q^2 should not depend on the characteristic")
    o, n = 3, 7
    for q in (7, 8, 11, 13, 16, 17):
        F = GF(q)
        rng = random.Random(8250 + q)
        diffs = []
        for _ in range(N):
            counts = []
            for A0, A1 in (gen_key(F, rng, o, n, 2)[2], uniform_key(F, rng, n, 2)):
                c = 0
                for lam in F.elements():
                    A = [[F.add(A0[i][j], F.mul(lam, A1[i][j])) for j in range(n)] for i in range(n)]
                    c += rref_and_nullspace(F, A, n)[0] <= n - 1
                counts.append(c)
            diffs.append(counts[0] - counts[1])
        m, var = mean_var(diffs)
        print(f"  {F.name:9s} bias {m / q:+.4f} +- {math.sqrt(var / N) / q:.4f} | bias x q^2 = {m * q:+.3f} "
              f"+- {math.sqrt(var / N) * q:.3f}")


def run_d3():
    print("\n[D3] Trace moment tr(M1 M0^-1 M2 M0^-1): chi^2 against uniform on F_q")
    N = 600 if QUICK else 1500
    out = {}
    for F in [GF(11), GF(16), GF(8)]:
        df = F.q - 1
        crit = chi2_crit99(df)
        for o, n in [(3, 6), (3, 9)]:
            rng = random.Random(8300 + F.q * 7 + n)
            hist = {"b": [0] * F.q, "u": [0] * F.q}
            for _ in range(N):
                for key in ("b", "u"):
                    Ms = gen_key(F, rng, o, n, 3)[2] if key == "b" else uniform_key(F, rng, n, 3)
                    inv0 = mat_inv(F, Ms[0])
                    if inv0 is None:
                        continue
                    W1, W2 = mat_mul(F, Ms[1], inv0), mat_mul(F, Ms[2], inv0)
                    P = mat_mul(F, W1, W2)
                    tr = 0
                    for i in range(n):
                        tr = F.add(tr, P[i][i])
                    hist[key][tr] += 1
            chi = {}
            for key in ("b", "u"):
                tot = sum(hist[key])
                exp = tot / F.q
                chi[key] = sum((h - exp) ** 2 / exp for h in hist[key])
            out[(F.q, n)] = (chi["b"], crit)
            print(f"  {F.name:9s} o={o} n={n} | chi^2 (df={df}, 99% point {crit:.1f}): "
                  f"BiVine={chi['b']:6.2f} uniform={chi['u']:6.2f}")
    return out


def algebra_closure_dim(F, gens, n):
    """dim of the unital algebra generated by gens[0], gens[1] (closure under left multiplication)."""
    n2 = n * n
    pivots = {}
    basis = []

    def try_add(M):
        v = [M[i][j] for i in range(n) for j in range(n)]
        for col in sorted(pivots):
            if v[col]:
                f, pr = v[col], pivots[col]
                for j in range(col, n2):
                    if pr[j]:
                        v[j] = F.sub(v[j], F.mul(f, pr[j]))
        lead = next((j for j in range(n2) if v[j]), None)
        if lead is None:
            return
        il = F.inv(v[lead])
        pivots[lead] = [F.mul(x, il) for x in v]
        basis.append(M)

    try_add([[1 if i == j else 0 for j in range(n)] for i in range(n)])
    qi = 0
    while qi < len(basis) and len(basis) < n2:
        cur = basis[qi]
        qi += 1
        for G in gens[:2]:
            try_add(mat_mul(F, G, cur))
            if len(basis) == n2:
                break
    return len(basis)


def run_d4():
    print("\n[D4] Associative closure dim F_q[W_1, W_2], W_i = M0^-1 M_i")
    for F in FIELDS_MAIN:
        for o, n in [(3, 6), (4, 8), (3, 8), (3, 9), (4, 12)]:
            K = max(3, n - o)
            rng = random.Random(8400 + F.q * 7 + o * 100 + n)
            while True:
                Ms = gen_key(F, rng, o, n, K)[2]
                inv0 = mat_inv(F, Ms[0])
                if inv0 is not None:
                    break
            d_b = algebra_closure_dim(F, [mat_mul(F, inv0, Ms[i]) for i in range(1, K)], n)
            while True:
                Mu = uniform_key(F, rng, n, K)
                inv0 = mat_inv(F, Mu[0])
                if inv0 is not None:
                    break
            d_u = algebra_closure_dim(F, [mat_mul(F, inv0, Mu[i]) for i in range(1, K)], n)
            parabolic = n * n - o * (n - o)
            print(f"  {F.name:9s} o={o} n={n:2d} | dim BiVine={d_b:3d} uniform={d_u:3d} n^2={n * n:3d} "
                  f"parabolic={parabolic:3d}")
            assert d_u == n * n
            if n == 2 * o:
                assert d_b <= parabolic, "n = 2o: W_i preserve O_R, so the closure is parabolic"
            else:
                assert d_b == n * n, f"closure is not the full matrix algebra over {F.name} at o={o} n={n}"


def run_e2():
    print("\n" + "=" * 100)
    print("E2 (D1-D4): decision distinguishers, Z_bip against uniform; small fields amplify q^-1 biases")
    print("=" * 100)
    run_d1()
    zs = run_d2()
    d3 = run_d3()
    run_d4()
    # D2: the corank >= 1 bias of characteristic 2 must lie between its odd neighbours' biases,
    # widened by four combined standard errors. At n = 2o every field shows the same large bias
    # (det(M0 + lam M1) then has a degree-o factor from the invariant pair (O_R, O_L^perp)). At
    # n = 2o + 1 every field shows a bias of about 1/q^2 (M_i maps O_R into the (o+1)-dim O_L^perp).
    for q2, (qa, qb) in D2_NEIGHBOURS.items():
        for n in (6, 7, 9):
            b2, se2 = zs[(q2, n)]["1"][2:]
            (ba, sa), (bb, sb) = zs[(qa, n)]["1"][2:], zs[(qb, n)]["1"][2:]
            lo, hi = min(ba, bb), max(ba, bb)
            tol = 4 * math.sqrt(se2 ** 2 + max(sa, sb) ** 2)
            assert lo - tol <= b2 <= hi + tol, f"D2: GF({q2}) bias {b2:+.4f} outside GF({qa})/GF({qb}) [{lo:+.4f}, {hi:+.4f}] at n={n}"
    for q in (3, 4, 5, 7, 8, 11, 13, 16, 17):
        assert zs[(q, 6)]["1"][2] > 0, "n = 2o: BiVine pencils are singular more often in every field"
    # D3: over the characteristic-2 fields, BiVine must look like the uniform control.
    bad3 = [(q, n, c) for (q, n), (c, crit) in d3.items() if c > crit * 1.25]
    assert not bad3, f"D3 deviation: {bad3}"
    print("  -> D1-D4 behave the same in characteristic 2 as over the odd fields: the only signal is the "
          "known n = 2o structure.")


# =============================================================================
# E3: Kipnis-Shamir invariant-subspace key recovery at r = n/o = 2 (and the r = 3 control)
# =============================================================================

def ks_break(F, o, n, seed):
    rng = random.Random(seed)
    O_L, O_R, Ms = gen_key(F, rng, o, n, max(3, o))
    inv0 = mat_inv(F, Ms[0])
    if inv0 is None:
        return None
    W = mat_mul(F, inv0, Ms[1])
    try:
        chi = charpoly_via_krylov(F, W, rng)
    except RuntimeError:
        return None
    # Primary components: f^e for each irreducible f with multiplicity e.
    comps = []
    for f, e in poly_factor(F, chi, rng):
        g = [1]
        for _ in range(e):
            g = poly_mul(F, g, f)
        comps.append(g)
    degs = sorted(len(g) - 1 for g in comps)
    found = False
    checked = 0
    for size in range(1, len(comps)):
        for idx in itertools.combinations(range(len(comps)), size):
            if sum(len(comps[i]) - 1 for i in idx) != o:
                continue
            checked += 1
            fO = [1]
            for i in idx:
                fO = poly_mul(F, fO, comps[i])
            _, _, cand_R = rref_and_nullspace(F, eval_poly_mat(F, fO, W), n)
            if len(cand_R) != o:
                continue
            imgs = [mat_vec(F, Ms[k], v) for k in range(min(len(Ms), 4)) for v in cand_R]
            rk_img, _, cand_L = rref_and_nullspace(F, imgs, n)
            if rk_img == n - o and len(cand_L) == o:
                if subspace_equal(F, O_R, cand_R, o, n) and subspace_equal(F, O_L, cand_L, o, n):
                    found = True
                    break
        if found:
            break
    return degs, checked, found


def run_e3():
    print("\n" + "=" * 100)
    print("E3: Kipnis-Shamir invariant-subspace key recovery (public key only)")
    print("=" * 100)
    os_r2 = [4, 6, 8] if QUICK else [4, 6, 8, 10, 12]
    for F in FIELDS_MAIN:
        for r, os_ in ((2, os_r2), (3, [3, 4])):
            wins = trials = 0
            for o in os_:
                n = r * o
                for s in range(3):
                    t0 = time.perf_counter()
                    res = ks_break(F, o, n, seed=9000 + 101 * o + 7 * s + F.q)
                    if res is None:
                        continue
                    degs, checked, found = res
                    trials += 1
                    wins += found
                    if s == 0:
                        print(f"  {F.name:9s} r={r} o={o:2d} n={n:2d} | factor degrees {degs} | "
                              f"{checked} subsets of degree o | recovered (O_L, O_R): {found} "
                              f"({(time.perf_counter() - t0) * 1000:.0f} ms)")
            print(f"  {F.name:9s} r={r}: {wins}/{trials} keys recovered")
            if r == 2:
                assert wins == trials, f"KS should recover every r = 2 key over {F.name}"
            else:
                assert wins == 0, f"KS should fail at r = 3 over {F.name}"
    print("  -> the r = 2 break works identically over GF(256), and fails at r = 3 in both fields.")


# =============================================================================
# E4: multi-ciphertext compound-matrix key recovery (3A), r_E = 1, no public key
# =============================================================================

def compound_attack(F, o, n, K, seed):
    """Unknowns: products pl_L[I] pl_R[J] of Plucker coordinates of 2-dim subspaces X of O_L and
    Y of O_R supported on the first m = v + 2 coordinates. Each ciphertext gives one linear
    equation det(X^T C Y) = sum_{I,J} pl_X[I] det(C[I,J]) pl_Y[J] = 0 (Cauchy-Binet), because
    X^T C Y = X^T U V^T Y has rank <= 1."""
    rng = random.Random(seed)
    O_L, O_R, Ms = gen_key(F, rng, o, n, K)
    v = n - o
    m = v + 2
    subs = list(itertools.combinations(range(m), 2))
    p = len(subs)
    nv = p * p
    T = nv + 10
    rows = []
    for _ in range(T):
        C = encrypt(F, rng, Ms, n, 1)
        rows.append([det(F, [[C[i][j] for j in J] for i in I]) for I in subs for J in subs])
    rk, _, ns = rref_and_nullspace(F, rows, nv)

    def pl(O, a, b):
        return F.sub(F.mul(O[a][0], O[b][1]), F.mul(O[b][0], O[a][1]))

    # Columns 0 and 1 of [S; I] vanish on coordinates v+2..n-1, so they span such an X (or Y).
    pl_L = [pl(O_L, a, b) for a, b in subs]
    pl_R = [pl(O_R, a, b) for a, b in subs]
    gt = [F.mul(x, y) for x in pl_L for y in pl_R]
    in_ker = all(F.dot(r, gt) == 0 for r in rows)
    recovered = False
    if len(ns) == 1:
        nz = next(j for j in range(nv) if gt[j])
        s = F.mul(ns[0][nz], F.inv(gt[nz]))
        recovered = all(F.mul(gt[j], s) == ns[0][j] for j in range(nv))
    return {"T": T, "nv": nv, "rank": rk, "null": len(ns), "in_ker": in_ker, "recovered": recovered}


def run_e4():
    print("\n" + "=" * 100)
    print("E4 (3A): multi-ciphertext compound-matrix key recovery, r_E = 1, no public key used")
    print("=" * 100)
    cases = [(3, 6, 3), (3, 6, 6), (2, 6, 4)]
    outcome = {}
    for F in FIELDS_MAIN:
        for o, n, K in cases:
            t0 = time.perf_counter()
            r = compound_attack(F, o, n, K, seed=60001 + 13 * K + o)
            outcome[(F.q, o, n, K)] = (r["rank"], r["null"], r["recovered"])
            print(f"  {F.name:9s} o={o} n={n} K={K} | {r['T']} ciphertexts, {r['T']}x{r['nv']} | rank={r['rank']} "
                  f"null={r['null']} secret in kernel={r['in_ker']} | recovered={r['recovered']} "
                  f"({time.perf_counter() - t0:.1f} s)")
            assert r["in_ker"]
    for (q, o, n, K), res in outcome.items():
        if q != 251:
            assert res == outcome[(251, o, n, K)], f"3A differs between GF(251) and GF({q}) at o={o} n={n} K={K}"
    print("  -> same ranks, kernel dimensions and recoveries over GF(256) as over GF(251).")


def main():
    if "--d2-scaling" in sys.argv:
        run_d2_scaling(int(sys.argv[sys.argv.index("--d2-scaling") + 1]))
        return
    t0 = time.perf_counter()
    run_e1()
    run_e2()
    run_e3()
    run_e4()
    print(f"\nAll four experiments: no characteristic-2 deviation ({time.perf_counter() - t0:.0f} s).")


if __name__ == "__main__":
    main()
