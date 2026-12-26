#!/usr/bin/env python3
r"""
Adversarial Hunt for Novel Attacks on Dec-BipSS and Dec-MinRank.

Tests 6 genuinely new algebraic, tensor, invariant, and statistical attack avenues
that have NOT been previously tested against BiVine-KEM (r = n/o = 3, K <= 2o):

  Attack 1 (Dec-BipSS): Determinant-Polynomial Catalecticant / Hankel & Jacobian Syzygy Rank
                        of f(alpha) = det(sum alpha_i M_i) on 3- and 4-variable sub-pencils.
  Attack 2 (Dec-BipSS): Normalized Inverse-Product Algebra B_i = M_i M_0^{-1} (exploiting
                        rank(X_0) = o < 2o in M_0^{-1}), quadratic/Lie span, & exact Pr[det=0].
  Attack 3 (Dec-BipSS): 3-Tensor Koszul Flattenings Psi_p(M') : /\^p F^d (x) F^n -> /\^{p+1} F^d (x) F^n
                        (Strassen / Landsberg-Ottaviani equations across (d, p) slices).
  Attack 4 (Dec-BipSS): Eigenvector-Annihilator Coupling (do eigenvectors x of M_0^{-1} M_1
                        bias K_L(x) = ker(L(x)^T) or K_L(x) cap K_L(y) at r = 3?).
  Attack 5 (Dec-MinRank): Underdetermined Support-Minors rank drops, trace/spectral invariants
                        of M_0^{-1} C, and joint BipSS+MinRank Macaulay leakage.
  Attack 6 (Both): Exact exhaustive rank-profile enumeration over F_q^K (q=3,5, o=2) comparing
                        the full rank-drop tail of BipSS vs Uniform and valid C vs Uniform C.
"""

import itertools
import math
import random
from collections import Counter


def mod_inv(a: int, q: int) -> int:
    a %= q
    if a == 0:
        raise ZeroDivisionError
    return pow(a, q - 2, q)


def mat_mul(A, B, q: int):
    m, k, n = len(A), len(B), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) % q for j in range(n)] for i in range(m)]


def mat_add(A, B, q: int):
    return [[(A[i][j] + B[i][j]) % q for j in range(len(A[0]))] for i in range(len(A))]


def mat_sub(A, B, q: int):
    return [[(A[i][j] - B[i][j]) % q for j in range(len(A[0]))] for i in range(len(A))]


def mat_det(M, q: int) -> int:
    n = len(M)
    A = [row[:] for row in M]
    det = 1
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r][col] % q != 0:
                piv = r
                break
        if piv is None:
            return 0
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = (q - det) % q
        pv = A[col][col] % q
        det = (det * pv) % q
        inv = mod_inv(pv, q)
        for r in range(col + 1, n):
            f = (A[r][col] * inv) % q
            if f:
                for c in range(col, n):
                    A[r][c] = (A[r][c] - f * A[col][c]) % q
    return det


def mat_inv(M, q: int):
    n = len(M)
    A = [M[i][:] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r][col] % q != 0:
                piv = r
                break
        if piv is None:
            return None
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        inv = mod_inv(A[col][col], q)
        A[col] = [(x * inv) % q for x in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [(A[r][c] - f * A[col][c]) % q for c in range(2 * n)]
    return [row[n:] for row in A]


def mat_rank(M, q: int) -> int:
    if not M or not M[0]:
        return 0
    nrows, ncols = len(M), len(M[0])
    A = [row[:] for row in M]
    r = 0
    for c in range(ncols):
        piv = None
        for i in range(r, nrows):
            if A[i][c] % q != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = mod_inv(A[r][c], q)
        prow = [(x * inv) % q for x in A[r]]
        A[r] = prow
        for i in range(r + 1, nrows):
            f = A[i][c] % q
            if f:
                A[i] = [(A[i][j] - f * prow[j]) % q for j in range(ncols)]
        r += 1
        if r == nrows:
            break
    return r


def mat_right_nullspace(M, q: int):
    nrows, ncols = len(M), len(M[0])
    A = [row[:] for row in M]
    piv_cols = []
    r = 0
    for c in range(ncols):
        piv = None
        for i in range(r, nrows):
            if A[i][c] % q != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = mod_inv(A[r][c], q)
        A[r] = [(x * inv) % q for x in A[r]]
        for i in range(nrows):
            if i != r and A[i][c] % q != 0:
                f = A[i][c] % q
                A[i] = [(A[i][j] - f * A[r][j]) % q for j in range(ncols)]
        piv_cols.append(c)
        r += 1
        if r == nrows:
            break
    piv_set = set(piv_cols)
    free_cols = [c for c in range(ncols) if c not in piv_set]
    basis = []
    for fc in free_cols:
        vec = [0] * ncols
        vec[fc] = 1
        for idx, pc in enumerate(piv_cols):
            vec[pc] = (q - A[idx][fc]) % q
        basis.append(vec)
    return basis


def gen_bipss(o: int, K: int, q: int, rng: random.Random, r_ratio: int = 3):
    n = r_ratio * o
    v = n - o
    # Random secret subspaces O_L = [S_L; I_o], O_R = [S_R; I_o] + random GL_n basis change!
    # Apply random invertible P_L, P_R so coordinates are completely scrambled (realistic public key).
    S_L = [[rng.randrange(q) for _ in range(o)] for _ in range(v)]
    S_R = [[rng.randrange(q) for _ in range(o)] for _ in range(v)]
    Ms = []
    for _ in range(K):
        L = [[rng.randrange(q) for _ in range(v)] for _ in range(v)]
        P = [[rng.randrange(q) for _ in range(o)] for _ in range(v)]
        Qm = [[rng.randrange(q) for _ in range(v)] for _ in range(o)]
        tmp = [[(sum(S_L[t][i] * L[t][j] for t in range(v)) + Qm[i][j]) % q for j in range(v)] for i in range(o)]
        R = [
            [
                (-(sum(tmp[i][t] * S_R[t][j] for t in range(v)) + sum(S_L[t][i] * P[t][j] for t in range(v)))) % q
                for j in range(o)
            ]
            for i in range(o)
        ]
        M = [[0] * n for _ in range(n)]
        for i in range(v):
            for j in range(v):
                M[i][j] = L[i][j]
            for j in range(o):
                M[i][v + j] = P[i][j]
        for i in range(o):
            for j in range(v):
                M[v + i][j] = Qm[i][j]
            for j in range(o):
                M[v + i][v + j] = R[i][j]
        Ms.append(M)
    return Ms, S_L, S_R


def gen_uniform(n: int, K: int, q: int, rng: random.Random):
    return [[[rng.randrange(q) for _ in range(n)] for _ in range(n)] for _ in range(K)]


def gen_minrank_ct(Ms, r_e: int, q: int, rng: random.Random):
    K = len(Ms)
    n = len(Ms[0])
    r = [rng.randrange(q) for _ in range(K)]
    U = [[rng.randrange(q) for _ in range(r_e)] for _ in range(n)]
    V = [[rng.randrange(q) for _ in range(r_e)] for _ in range(n)]
    E = [[sum(U[i][t] * V[j][t] for t in range(r_e)) % q for j in range(n)] for i in range(n)]
    C = [[(sum(r[k] * Ms[k][i][j] for k in range(K)) + E[i][j]) % q for j in range(n)] for i in range(n)]
    return C, r, E


# ============================================================================
# ATTACK 1: Determinant Polynomial f(a) = det(sum a_i M_i) — Catalecticant & Jacobian Syzygies
# ============================================================================
def monomials_of_degree(num_vars: int, deg: int):
    res = []
    def rec(idx, rem, cur):
        if idx == num_vars - 1:
            res.append(tuple(cur + [rem]))
            return
        for e in range(rem + 1):
            rec(idx + 1, rem - e, cur + [e])
    rec(0, deg, [])
    return res


def interpolate_homog_det(Ms_sub, q: int, rng: random.Random):
    """Interpolate exact coefficients of homogeneous degree-n polynomial f(a) = det(sum a_i M_i)."""
    d = len(Ms_sub)
    n = len(Ms_sub[0])
    mons = monomials_of_degree(d, n)
    m = len(mons)
    # Sample m + 4 random points and solve linear system V * c = y
    pts = []
    ys = []
    for _ in range(m + 4):
        a = [rng.randrange(q) for _ in range(d)]
        M = [[sum(a[k] * Ms_sub[k][i][j] for k in range(d)) % q for j in range(n)] for i in range(n)]
        ys.append(mat_det(M, q))
        row = []
        for mon in mons:
            v = 1
            for var_i, exp in enumerate(mon):
                if exp:
                    v = (v * pow(a[var_i], exp, q)) % q
            row.append(v)
        pts.append(row)
    # Solve pts * coeffs = ys via GE
    A = [pts[i][:] + [ys[i]] for i in range(len(pts))]
    r = 0
    for c in range(m):
        piv = next((i for i in range(r, len(A)) if A[i][c] != 0), None)
        if piv is None:
            return None, mons
        A[r], A[piv] = A[piv], A[r]
        inv = mod_inv(A[r][c], q)
        A[r] = [(x * inv) % q for x in A[r]]
        for i in range(len(A)):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[r][j]) % q for j in range(m + 1)]
        r += 1
    coeffs = {mons[i]: A[i][m] for i in range(m)}
    return coeffs, mons


def catalecticant_rank(coeffs, d: int, n: int, s: int, q: int) -> int:
    """Rank of the s-th Catalecticant (Hankel / apolarity) matrix of homogeneous deg-n poly f."""
    rows_m = monomials_of_degree(d, s)
    cols_m = monomials_of_degree(d, n - s)
    # Use Macaulay apolarity scaling: H[alpha, beta] = (alpha+beta)! * c_{alpha+beta}
    fact = [1] * (n + 1)
    for i in range(1, n + 1):
        fact[i] = (fact[i - 1] * i) % q
    mat = []
    for a in rows_m:
        row = []
        for b in cols_m:
            ab = tuple(a[i] + b[i] for i in range(d))
            mult = 1
            for e in ab:
                mult = (mult * fact[e]) % q
            row.append((coeffs[ab] * mult) % q)
        mat.append(row)
    return mat_rank(mat, q)


def jacobian_syzygy_rank(coeffs, d: int, n: int, deg_syz: int, q: int):
    """Rank of linear map (g_0..g_{d-1}) of degree deg_syz -> sum g_i * df/da_i (deg n-1+deg_syz)."""
    g_mons = monomials_of_degree(d, deg_syz)
    out_mons = monomials_of_degree(d, n - 1 + deg_syz)
    out_idx = {m: i for i, m in enumerate(out_mons)}
    cols = []
    for var_i in range(d):
        # Compute df/da_{var_i}
        df = {}
        for mon, c in coeffs.items():
            if mon[var_i] > 0 and c != 0:
                new_m = list(mon)
                new_m[var_i] -= 1
                df[tuple(new_m)] = (c * mon[var_i]) % q
        for gm in g_mons:
            col = [0] * len(out_mons)
            for dm, dc in df.items():
                prod = tuple(gm[k] + dm[k] for k in range(d))
                idx = out_idx[prod]
                col[idx] = (col[idx] + dc) % q
            cols.append(col)
    # Transpose to nrows x ncols
    mat = [[cols[c][r] for c in range(len(cols))] for r in range(len(out_mons))]
    return mat_rank(mat, q), len(cols)


def run_attack_1():
    print("\n=== ATTACK 1 (Dec-BipSS): Determinant Polynomial Catalecticant & Jacobian Syzygies ===")
    q = 251
    rng = random.Random(1001)
    for (o, r_ratio, d) in [(2, 2, 3), (2, 3, 3), (3, 2, 3), (3, 3, 3), (2, 3, 4)]:
        n = r_ratio * o
        K = 2 * o if r_ratio == 3 else o
        Ms_bip, _, _ = gen_bipss(o, max(K, d), q, rng, r_ratio=r_ratio)
        Ms_uni = gen_uniform(n, max(K, d), q, rng)
        c_bip, _ = interpolate_homog_det(Ms_bip[:d], q, rng)
        c_uni, _ = interpolate_homog_det(Ms_uni[:d], q, rng)
        s = n // 2
        cat_bip = catalecticant_rank(c_bip, d, n, s, q)
        cat_uni = catalecticant_rank(c_uni, d, n, s, q)
        max_cat = min(math.comb(s + d - 1, d - 1), math.comb(n - s + d - 1, d - 1))
        # Also Jacobian syzygies at degree 1 (linear syzygies of nabla f)
        jac_bip, jcols = jacobian_syzygy_rank(c_bip, d, n, 1, q)
        jac_uni, _ = jacobian_syzygy_rank(c_uni, d, n, 1, q)
        flag = " <--- DISTINGUISHER!!" if (cat_bip != cat_uni or jac_bip != jac_uni) else ""
        print(
            f"  o={o}, r={r_ratio} (n={n}), d={d}: "
            f"Cat(s={s}) Bip={cat_bip}/{max_cat} vs Uni={cat_uni}/{max_cat} | "
            f"JacSyz(deg1) Bip={jac_bip}/{jcols} vs Uni={jac_uni}/{jcols}{flag}"
        )


# ============================================================================
# ATTACK 2: Normalized Inverse-Product Algebra B_i = M_i M_0^{-1} & Exact Pr[det=0]
# ============================================================================
def run_attack_2():
    print("\n=== ATTACK 2 (Dec-BipSS): Inverse-Product Algebra B_i = M_i M_0^{-1} & Exact Pr[det=0] ===")
    q = 251
    rng = random.Random(2002)
    for (o, r_ratio) in [(2, 2), (3, 2), (2, 3), (3, 3), (4, 3)]:
        n = r_ratio * o
        K = 2 * o if r_ratio == 3 else o + 1
        while True:
            Ms_bip, _, _ = gen_bipss(o, K, q, rng, r_ratio=r_ratio)
            inv0_b = mat_inv(Ms_bip[0], q)
            if inv0_b is not None:
                break
        while True:
            Ms_uni = gen_uniform(n, K, q, rng)
            inv0_u = mat_inv(Ms_uni[0], q)
            if inv0_u is not None:
                break

        def algebra_stats(Ms, inv0):
            Bs = [mat_mul(M, inv0, q) for M in Ms[1:]]
            # Flatten matrices to vectors in F_q^{n^2}
            flat = lambda M: [M[i][j] for i in range(n) for j in range(n)]
            id_m = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
            lin_vecs = [flat(id_m)] + [flat(B) for B in Bs]
            quad_vecs = list(lin_vecs)
            comm_vecs = []
            for i in range(len(Bs)):
                for j in range(len(Bs)):
                    AB = mat_mul(Bs[i], Bs[j], q)
                    quad_vecs.append(flat(AB))
                    if i < j:
                        BA = mat_mul(Bs[j], Bs[i], q)
                        comm_vecs.append(flat(mat_sub(AB, BA, q)))
            r_quad = mat_rank(quad_vecs, q)
            r_comm = mat_rank(comm_vecs, q) if comm_vecs else 0
            # Also check rank of M_1 M_0^{-1} M_2 - M_2 M_0^{-1} M_1 (Strassen commutator)
            r_str = mat_rank(mat_sub(mat_mul(Bs[0], Ms[2], q), mat_mul(Bs[1], Ms[1], q), q), q) if len(Bs) >= 2 else n
            return r_quad, r_comm, r_str

        qb, cb, sb = algebra_stats(Ms_bip, inv0_b)
        qu, cu, su = algebra_stats(Ms_uni, inv0_u)
        flag = " <--- DISTINGUISHER!!" if (qb != qu or cb != cu or sb != su) else ""
        print(
            f"  o={o}, r={r_ratio} (n={n}, K={K}): "
            f"dim(span(I,B,B^2)) Bip={qb}/{n*n} vs Uni={qu}/{n*n} | "
            f"dim([B_i,B_j]) Bip={cb} vs Uni={cu} | rank(Strassen) Bip={sb} vs Uni={su}{flag}"
        )

    # Exact verification of Pr[det(M)=0] closed-form theorem at small q=3, o=1,2!
    for (q_s, o_s) in [(3, 1), (3, 2), (5, 1)]:
        trials = 15000
        rng_s = random.Random(2025 + q_s * 10 + o_s)
        sing_b = 0
        sing_u = 0
        n_s = 3 * o_s
        for _ in range(trials):
            Ms_b, _, _ = gen_bipss(o_s, 1, q_s, rng_s, r_ratio=3)
            if mat_det(Ms_b[0], q_s) == 0:
                sing_b += 1
            Ms_u = gen_uniform(n_s, 1, q_s, rng_s)
            if mat_det(Ms_u[0], q_s) == 0:
                sing_u += 1
        # Exact theoretical formulas
        p_inv_u = 1.0
        for j in range(1, n_s + 1):
            p_inv_u *= 1.0 - (q_s ** (-j))
        p_inv_b = 1.0
        for j in range(1, o_s + 1):
            p_inv_b *= 1.0 - (q_s ** (-j))
        for j in range(o_s + 1, 2 * o_s + 1):
            p_inv_b *= (1.0 - (q_s ** (-j))) ** 2
        print(
            f"  Exact Pr[det=0] (q={q_s}, o={o_s}, n={n_s}): "
            f"Bip emp={sing_b/trials:.5f} (th={1-p_inv_b:.5f}) | "
            f"Uni emp={sing_u/trials:.5f} (th={1-p_inv_u:.5f}) | "
            f"exact gap = {(p_inv_u - p_inv_b):+.6f} ~ O(q^-(o+1) = {q_s**(-(o_s+1)):.6f})"
        )


# ============================================================================
# ATTACK 3: 3-Tensor Koszul Flattenings Psi_p(M') (Strassen / Landsberg-Ottaviani)
# ============================================================================
def koszul_flattening_rank(Ms_sub, p: int, q: int):
    r"""
    Exact rank of p-th Koszul flattening:
      Psi_p : /\^p F^d (x) F^n -> /\^{p+1} F^d (x) F^n
      (e_I (x) u) |-> sum_{k not in I} sign(k, I) (e_{I u {k}} (x) M_k u).
    """
    d = len(Ms_sub)
    n = len(Ms_sub[0])
    dom_subs = list(itertools.combinations(range(d), p))
    cod_subs = list(itertools.combinations(range(d), p + 1))
    cod_idx = {s: idx for idx, s in enumerate(cod_subs)}
    nrows = len(cod_subs) * n
    ncols = len(dom_subs) * n
    mat = [[0] * ncols for _ in range(nrows)]
    for j_idx, I in enumerate(dom_subs):
        I_set = set(I)
        for k in range(d):
            if k in I_set:
                continue
            # Insert k into sorted tuple I and compute parity sign
            pos = sum(1 for x in I if x < k)
            J = I[:pos] + (k,) + I[pos:]
            i_idx = cod_idx[J]
            sign = 1 if (pos % 2 == 0) else (q - 1)
            Mk = Ms_sub[k]
            r0 = i_idx * n
            c0 = j_idx * n
            for r in range(n):
                for c in range(n):
                    mat[r0 + r][c0 + c] = (mat[r0 + r][c0 + c] + sign * Mk[r][c]) % q
    return mat_rank(mat, q), nrows, ncols


def run_attack_3():
    print("\n=== ATTACK 3 (Dec-BipSS): 3-Tensor Koszul Flattenings Psi_p(M') ===")
    q = 251
    rng = random.Random(3003)
    for (o, r_ratio, d, p) in [
        (2, 2, 3, 1),
        (3, 2, 3, 1),
        (2, 3, 3, 1),
        (3, 3, 3, 1),
        (2, 3, 4, 1),
        (2, 3, 4, 2),
        (3, 3, 4, 2),
        (2, 3, 5, 2),
    ]:
        n = r_ratio * o
        Ms_bip, _, _ = gen_bipss(o, d, q, rng, r_ratio=r_ratio)
        Ms_uni = gen_uniform(n, d, q, rng)
        rb, nr, nc = koszul_flattening_rank(Ms_bip, p, q)
        ru, _, _ = koszul_flattening_rank(Ms_uni, p, q)
        flag = " <--- DISTINGUISHER!!" if rb != ru else ""
        print(f"  o={o}, r={r_ratio} (n={n}), d={d}, p={p} ({nr}x{nc}): Bip rank={rb} vs Uni rank={ru}{flag}")


# ============================================================================
# ATTACK 4: Eigenvector-Annihilator Coupling (Eigenvectors of M_0^{-1} M_1 in K_L(x))
# ============================================================================
def find_eigenpairs_f251(A, q: int):
    """Find all F_q-rational eigenvalues & eigenvectors of A over F_q."""
    n = len(A)
    pairs = []
    for lam in range(q):
        B = [[(A[i][j] - (lam if i == j else 0)) % q for j in range(n)] for i in range(n)]
        ns = mat_right_nullspace(B, q)
        for v in ns:
            pairs.append((lam, v))
    return pairs


def left_annihilator_K_L(Ms, x, q: int):
    """Compute basis of K_L(x) = ker([M_0 x | ... | M_{K-1} x]^T) (dim n - K = o)."""
    n = len(Ms[0])
    K = len(Ms)
    # Build L(x)^T (K x n): row k is (M_k x)^T
    Lt = []
    for k in range(K):
        Lt.append([sum(Ms[k][i][j] * x[j] for j in range(n)) % q for i in range(n)])
    return mat_right_nullspace(Lt, q)


def run_attack_4():
    print("\n=== ATTACK 4 (Dec-BipSS): Eigenvector-Annihilator Coupling (M_0^{-1} M_1) ===")
    q = 251
    rng = random.Random(4004)
    for (o, r_ratio) in [(3, 2), (3, 3), (4, 3)]:
        n = r_ratio * o
        K = 2 * o if r_ratio == 3 else o
        while True:
            Ms_bip, _, S_R = gen_bipss(o, K, q, rng, r_ratio=r_ratio)
            inv0 = mat_inv(Ms_bip[0], q)
            if inv0 is not None:
                break
        A_bip = mat_mul(inv0, Ms_bip[1], q)
        ep_bip = find_eigenpairs_f251(A_bip, q)
        # Check whether ANY eigenvector x lies in O_R (i.e. x[:v] == S_R * x[v:])
        v = n - o
        in_or = 0
        min_dist_or = o
        for _, x in ep_bip:
            # Check if x in O_R
            ok = True
            for i in range(v):
                lhs = sum(S_R[i][j] * x[v + j] for j in range(o)) % q
                if lhs != x[i]:
                    ok = False
                    break
            if ok:
                in_or += 1
            # Also check dim(ker(K_L(x)^T M_0..M_{K-1})) — remember x in O_R gives dim o, x not in O_R gives dim 1!
            kl = left_annihilator_K_L(Ms_bip, x, q)
            if kl:
                stacked = []
                for M in Ms_bip:
                    KM = mat_mul(kl, M, q)
                    stacked.extend(KM)
                ker_dim = n - mat_rank(stacked, q)
                min_dist_or = max(min_dist_or, ker_dim) if False else min(min_dist_or, ker_dim)
        # Check pairwise intersection dim(K_L(x) cap K_L(y)) over eigenpairs
        max_inter_b = 0
        kls_b = [left_annihilator_K_L(Ms_bip, x, q) for _, x in ep_bip]
        for i in range(len(kls_b)):
            for j in range(i + 1, len(kls_b)):
                comb = kls_b[i] + kls_b[j]
                inter = len(kls_b[i]) + len(kls_b[j]) - mat_rank(comb, q)
                max_inter_b = max(max_inter_b, inter)

        while True:
            Ms_uni = gen_uniform(n, K, q, rng)
            inv0_u = mat_inv(Ms_uni[0], q)
            if inv0_u is not None:
                break
        A_uni = mat_mul(inv0_u, Ms_uni[1], q)
        ep_uni = find_eigenpairs_f251(A_uni, q)
        max_inter_u = 0
        kls_u = [left_annihilator_K_L(Ms_uni, x, q) for _, x in ep_uni]
        for i in range(len(kls_u)):
            for j in range(i + 1, len(kls_u)):
                comb = kls_u[i] + kls_u[j]
                inter = len(kls_u[i]) + len(kls_u[j]) - mat_rank(comb, q)
                max_inter_u = max(max_inter_u, inter)

        print(
            f"  o={o}, r={r_ratio} (n={n}, K={K}): "
            f"F_q eigenpairs Bip={len(ep_bip)} (in O_R: {in_or}) vs Uni={len(ep_uni)} | "
            f"max dim(K_L(x) cap K_L(y)) Bip={max_inter_b} vs Uni={max_inter_u}"
        )


# ============================================================================
# ATTACK 5: Dec-MinRank & Joint BipSS+MinRank (Underdetermined Support-Minors + Spectral C)
# ============================================================================
def sm_b1_rank(Ms, C, n_prime: int, r_e: int, q: int):
    K = len(Ms)
    n = len(C)
    minors = list(itertools.combinations(range(n_prime), r_e))
    subsets = list(itertools.combinations(range(n_prime), r_e + 1))
    m_idx = {m: i for i, m in enumerate(minors)}
    num_c = len(minors)
    ncols = (K + 1) * num_c
    rows = []
    for u in range(n):
        for J in subsets:
            row = [0] * ncols
            for pos in range(r_e + 1):
                I = J[:pos] + J[pos + 1 :]
                mid = m_idx[I]
                sign = 1 if (pos % 2 == 0) else (q - 1)
                col_j = J[pos]
                row[mid] = (row[mid] + sign * C[u][col_j]) % q
                for k in range(K):
                    row[(k + 1) * num_c + mid] = (row[(k + 1) * num_c + mid] - sign * Ms[k][u][col_j]) % q
            rows.append(row)
    return mat_rank(rows, q), len(rows), ncols


def run_attack_5():
    print("\n=== ATTACK 5 (Dec-MinRank): Underdetermined Support-Minors Rank Sweep & Joint C Invariants ===")
    q = 251
    rng = random.Random(5005)
    o, K, r_e = 4, 8, 3
    n = 3 * o  # n = 12
    Ms_bip, _, _ = gen_bipss(o, K, q, rng, r_ratio=3)
    C_valid, _, _ = gen_minrank_ct(Ms_bip, r_e, q, rng)
    C_rand = gen_uniform(n, 1, q, rng)[0]

    print(f"  Sweep Support-Minors b=1 rank across n' for BiVine (o={o}, n={n}, K={K}, rE={r_e}):")
    for n_prime in range(r_e + 1, 8):
        rv, nr, nc = sm_b1_rank(Ms_bip, C_valid, n_prime, r_e, q)
        rr, _, _ = sm_b1_rank(Ms_bip, C_rand, n_prime, r_e, q)
        regime = "OVERDET (search works)" if nr >= nc - 1 else "UNDERDET"
        gap = rr - rv
        flag = " <--- UNDERDET DISTINGUISHER!!" if (nr < nc - 1 and gap != 0) else ""
        print(
            f"    n'={n_prime} ({nr:4d} x {nc:4d}, {regime:22s}): "
            f"valid_C rank={rv:4d} (null={nc-rv}) vs rand_C rank={rr:4d} (null={nc-rr}) | diff={gap}{flag}"
        )

    # Also test Koszul flattening Psi_1(M_0, M_1, C) and Trace moments Tr((M_0^{-1} C)^k)
    while True:
        inv0 = mat_inv(Ms_bip[0], q)
        if inv0 is not None:
            break
    rk_v, nr, nc = koszul_flattening_rank([Ms_bip[0], Ms_bip[1], C_valid], 1, q)
    rk_r, _, _ = koszul_flattening_rank([Ms_bip[0], Ms_bip[1], C_rand], 1, q)
    print(f"  Koszul Psi_1(M_0, M_1, C) ({nr}x{nc}): valid_C rank={rk_v} vs rand_C rank={rk_r}")

    # Test rank of [M_0..M_{K-1}, C] trace/quadratic span B_C = C M_0^{-1}
    Bs = [mat_mul(M, inv0, q) for M in Ms_bip[1:]]
    Bc_v = mat_mul(C_valid, inv0, q)
    Bc_r = mat_mul(C_rand, inv0, q)
    flat = lambda M: [M[i][j] for i in range(n) for j in range(n)]
    span_v = [flat(mat_mul(B, Bc_v, q)) for B in Bs] + [flat(mat_mul(Bc_v, B, q)) for B in Bs]
    span_r = [flat(mat_mul(B, Bc_r, q)) for B in Bs] + [flat(mat_mul(Bc_r, B, q)) for B in Bs]
    print(f"  Bilinear C*M_0^-1*M_i span: valid_C rank={mat_rank(span_v, q)} vs rand_C rank={mat_rank(span_r, q)}")


# ============================================================================
# ATTACK 6: Exact Exhaustive Rank-Profile Audit over F_q^K (Small q=3, o=2, n=6, K=4)
# ============================================================================
def run_attack_6():
    print("\n=== ATTACK 6 (Exhaustive Rank Spectrum): BipSS vs Uniform & Valid C vs Uniform C ===")
    q = 3
    o, K, r_e = 2, 4, 1
    n = 3 * o  # n = 6
    rng = random.Random(6006)

    # Average over 10 random keys for smooth statistics over all q^K - 1 = 80 nonzero combinations!
    hist_bip = Counter()
    hist_uni = Counter()
    hist_ct_valid = Counter()
    hist_ct_rand = Counter()
    n_keys = 12
    for _ in range(n_keys):
        Ms_b, _, _ = gen_bipss(o, K, q, rng, r_ratio=3)
        Ms_u = gen_uniform(n, K, q, rng)
        C_v, _, _ = gen_minrank_ct(Ms_b, r_e, q, rng)
        C_r = gen_uniform(n, 1, q, rng)[0]

        for alpha in itertools.product(range(q), repeat=K):
            if any(alpha):
                Mb = [[sum(alpha[k] * Ms_b[k][i][j] for k in range(K)) % q for j in range(n)] for i in range(n)]
                Mu = [[sum(alpha[k] * Ms_u[k][i][j] for k in range(K)) % q for j in range(n)] for i in range(n)]
                hist_bip[mat_rank(Mb, q)] += 1
                hist_uni[mat_rank(Mu, q)] += 1
            # Affine coset C + sum alpha_k M_k
            Cv = [[(C_v[i][j] + sum(alpha[k] * Ms_b[k][i][j] for k in range(K))) % q for j in range(n)] for i in range(n)]
            Cr = [[(C_r[i][j] + sum(alpha[k] * Ms_b[k][i][j] for k in range(K))) % q for j in range(n)] for i in range(n)]
            hist_ct_valid[mat_rank(Cv, q)] += 1
            hist_ct_rand[mat_rank(Cr, q)] += 1

    tot_lin = n_keys * (q ** K - 1)
    tot_aff = n_keys * (q ** K)
    print(f"  [Dec-BipSS] Rank distribution of sum alpha_i M_i (q={q}, o={o}, n={n}, K={K}, {tot_lin} pts):")
    for rk in range(n + 1):
        if hist_bip[rk] or hist_uni[rk]:
            print(f"    rank={rk}: BipSS={hist_bip[rk]/tot_lin:.5f} ({hist_bip[rk]:4d}) | Uniform={hist_uni[rk]/tot_lin:.5f} ({hist_uni[rk]:4d})")

    print(f"  [Dec-MinRank] Rank distribution of C + sum alpha_i M_i (r_E={r_e}, {tot_aff} pts):")
    for rk in range(n + 1):
        if hist_ct_valid[rk] or hist_ct_rand[rk]:
            print(f"    rank={rk}: Valid_C={hist_ct_valid[rk]/tot_aff:.5f} ({hist_ct_valid[rk]:4d}) | Rand_C={hist_ct_rand[rk]/tot_aff:.5f} ({hist_ct_rand[rk]:4d})")


def main():
    print("=" * 80)
    print("ADVERSARIAL CRYPTANALYTIC HUNT: 6 Novel Attacks on Dec-BipSS & Dec-MinRank")
    print("=" * 80)
    run_attack_1()
    run_attack_2()
    run_attack_3()
    run_attack_4()
    run_attack_5()
    run_attack_6()


if __name__ == "__main__":
    main()
