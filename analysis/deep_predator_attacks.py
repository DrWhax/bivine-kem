#!/usr/bin/env python3
"""
Deep Predator Cryptanalysis of Dec-BipSS and Dec-MinRank (Attacks 7-10).

Follows up on novel_distinguisher_hunt.py with 4 deeper algebraic attacks:
  Attack 7 (Dec-BipSS): Degree-3 Associative Algebra Closure F_q[B_1..B_{K-1}] (B_i = M_i M_0^{-1})
                        + Matrix-Tuple Intertwiner Space {(X, Y) : X M_i = M_i Y}.
  Attack 8 (Dec-BipSS): Nullity-Theorem Inverse-Oracle Attack!
                        Since M(alpha) has a fixed o x o zero block, the Nullity Theorem forces
                        EVERY inverse B_t = M(alpha^{(t)})^{-1} (unlimited T!) to have a FIXED
                        2o x 2o quotient block X_t of half-rank rank(X_t) = o (not 2o)!
                        Tests span{B_t}, quadratic span{B_t (x) B_t}, and Lambda^{o+1}(B_t)
                        compound-matrix nullspace (exact key-recovery/distinguishing dimension!).
  Attack 9 (Dec-MinRank): Underdetermined b=2 Support-Minors Macaulay rank sweep on valid C vs
                        random C (does b=2 syzygy structure drop rank BEFORE A_2 >= M_2?).
  Attack 10 (Both):     Gram/Normal symmetrization (M_i^T M_j, M_i^T C) & characteristic-poly /
                        trace-moment distribution of M_0^{-1} C on valid vs random C.
  Attack 11 (Dec-MinRank): Partial 1-Row Annihilator Support-Minors (keeps n' = (n-K) + s cols
                        so C(n-K-1, r_E) minor variables vanish identically with ZERO guessing
                        and ZERO secret key — real -0.58b speedup on BiVine-Chal-31, <1e-4b on L1/L3/L5!).
"""

import itertools
import math
import random

from novel_distinguisher_hunt import (
    gen_bipss,
    gen_minrank_ct,
    gen_uniform,
    mat_det,
    mat_inv,
    mat_mul,
    mat_rank,
    mat_right_nullspace,
    mod_inv,
)


# ============================================================================
# ATTACK 7: Degree-3 Associative Algebra Closure & Intertwiner Space
# ============================================================================
def run_attack_7():
    print("\n=== ATTACK 7 (Dec-BipSS): Degree-3 Algebra F_q[B_1..B_{K-1}] & Intertwiner Dim ===")
    q = 251
    rng = random.Random(7007)
    for (o, r_ratio) in [(2, 2), (3, 2), (2, 3), (3, 3)]:
        n = r_ratio * o
        K = 2 * o if r_ratio == 3 else o + 1
        while True:
            Ms_b, _, _ = gen_bipss(o, K, q, rng, r_ratio=r_ratio)
            inv0_b = mat_inv(Ms_b[0], q)
            if inv0_b is not None:
                break
        while True:
            Ms_u = gen_uniform(n, K, q, rng)
            inv0_u = mat_inv(Ms_u[0], q)
            if inv0_u is not None:
                break

        def deg3_dim(Ms, inv0):
            Bs = [mat_mul(M, inv0, q) for M in Ms[1:]]
            flat = lambda M: [M[i][j] for i in range(n) for j in range(n)]
            id_m = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
            vecs = [flat(id_m)] + [flat(B) for B in Bs]
            deg2 = []
            for A in Bs:
                for B in Bs:
                    P = mat_mul(A, B, q)
                    deg2.append(P)
                    vecs.append(flat(P))
            for P in deg2:
                for C in Bs:
                    vecs.append(flat(mat_mul(P, C, q)))
            return mat_rank(vecs, q)

        def intertwiner_dim(Ms):
            # Solve X M_i - M_i Y = 0 for X, Y in M_n (2*n^2 vars, K*n^2 eqs)
            ncols = 2 * n * n
            rows = []
            for M in Ms:
                for a in range(n):
                    for b in range(n):
                        row = [0] * ncols
                        for t in range(n):
                            # + X[a, t] * M[t, b]
                            row[a * n + t] = (row[a * n + t] + M[t][b]) % q
                            # - M[a, t] * Y[t, b]
                            row[n * n + t * n + b] = (row[n * n + t * n + b] - M[a][t]) % q
                        rows.append(row)
            return ncols - mat_rank(rows, q)

        db = deg3_dim(Ms_b, inv0_b)
        du = deg3_dim(Ms_u, inv0_u)
        ib = intertwiner_dim(Ms_b)
        iu = intertwiner_dim(Ms_u)
        flag = " <--- DISTINGUISHER!!" if (db != du or ib != iu) else ""
        print(
            f"  o={o}, r={r_ratio} (n={n}, K={K}): "
            f"dim(Alg_deg3) Bip={db}/{n*n} vs Uni={du}/{n*n} | "
            f"dim(Intertwiners) Bip={ib} vs Uni={iu}{flag}"
        )


# ============================================================================
# ATTACK 8: Nullity-Theorem Inverse-Oracle Attack (B_t = (sum alpha_i M_i)^{-1})
# ============================================================================
def compound_matrix_vec(M, s: int, q: int):
    """Flatten the s-th compound matrix Lambda^s(M) (all s x s minors of M)."""
    n = len(M)
    subs = list(itertools.combinations(range(n), s))
    out = []
    for I in subs:
        for J in subs:
            sub = [[M[r][c] for c in J] for r in I]
            out.append(mat_det(sub, q))
    return out


def run_attack_8():
    print("\n=== ATTACK 8 (Dec-BipSS): Nullity-Theorem Inverse-Oracle B_t = (sum alpha_i M_i)^{-1} ===")
    q = 251
    rng = random.Random(8008)

    # First verify the Nullity Theorem empirically on BipSS (o=2, n=6):
    # Every B_t = M(alpha)^{-1} has a FIXED 2o x 2o quotient block X_t of rank o (not 2o)!
    # So EVERY (o+1) x (o+1) minor of V_R^T B_t V_L vanishes -> Lambda^{o+1}(B_t) lies in a
    # PROPER SUBSPACE of F_q^{C(n, o+1)^2}?! LET'S TEST IT!!
    for (o, r_ratio) in [(1, 3), (2, 2), (2, 3)]:
        n = r_ratio * o
        K = 2 * o if r_ratio == 3 else o + 1
        Ms_b, _, _ = gen_bipss(o, K, q, rng, r_ratio=r_ratio)
        Ms_u = gen_uniform(n, K, q, rng)

        def sample_inverses(Ms, count):
            invs = []
            while len(invs) < count:
                alpha = [rng.randrange(q) for _ in range(K)]
                if not any(alpha):
                    continue
                M = [[sum(alpha[k] * Ms[k][i][j] for k in range(K)) % q for j in range(n)] for i in range(n)]
                Mi = mat_inv(M, q)
                if Mi is not None:
                    invs.append(Mi)
            return invs

        # 8A: Linear span of B_t = M(alpha)^{-1} inside F_q^{n^2}
        T_lin = n * n + 10
        invs_b = sample_inverses(Ms_b, T_lin)
        invs_u = sample_inverses(Ms_u, T_lin)
        flat = lambda M: [M[i][j] for i in range(n) for j in range(n)]
        rb_lin = mat_rank([flat(B) for B in invs_b], q)
        ru_lin = mat_rank([flat(B) for B in invs_u], q)
        flag_lin = " <--- LINEAR INVERSE DISTINGUISHER!!" if rb_lin != ru_lin else ""
        print(f"  [8A] o={o}, r={r_ratio} (n={n}, K={K}): dim span(M(a)^-1) Bip={rb_lin}/{n*n} vs Uni={ru_lin}/{n*n}{flag_lin}")

        # 8B: Compound matrix Lambda^{o+1}(M(a)^-1)!
        # Dimension of ambient space = C(n, o+1)^2.
        s = o + 1
        dim_amb = math.comb(n, s) ** 2
        if dim_amb <= 450:
            T_comp = dim_amb + 15
            invs_b2 = sample_inverses(Ms_b, T_comp)
            invs_u2 = sample_inverses(Ms_u, T_comp)
            rb_comp = mat_rank([compound_matrix_vec(B, s, q) for B in invs_b2], q)
            ru_comp = mat_rank([compound_matrix_vec(B, s, q) for B in invs_u2], q)
            # Nullity Theorem predicts AT LEAST C(v, o+1)^2 vanishing constraints in Lambda^{o+1}(B_t)!
            v = n - o
            pred_drop = math.comb(v, s) ** 2
            flag_c = " <--- COMPOUND INVERSE DISTINGUISHER!!" if rb_comp != ru_comp else ""
            print(
                f"  [8B] o={o}, r={r_ratio} (n={n}, s={s}): dim span(Lambda^{s}(M(a)^-1)) "
                f"Bip={rb_comp}/{dim_amb} (codim={dim_amb-rb_comp}) vs "
                f"Uni={ru_comp}/{dim_amb} (codim={dim_amb-ru_comp}) | "
                f"Nullity-Thm predicted drop >= C(v,o+1)^2 = {pred_drop}{flag_c}"
            )


# ============================================================================
# ATTACK 9: Underdetermined b=2 Support-Minors Macaulay Rank Sweep (Dec-MinRank)
# ============================================================================
def sm_b2_rank(Ms, C, n_prime: int, r_e: int, q: int):
    K = len(Ms)
    n = len(C)
    kh = K + 1
    As = [[[(q - C[u][j]) % q for j in range(n_prime)] for u in range(n)]]
    for M in Ms:
        As.append([[M[u][j] for j in range(n_prime)] for u in range(n)])
    r_subs = list(itertools.combinations(range(n_prime), r_e))
    sub_idx = {I: idx for idx, I in enumerate(r_subs)}
    num_c = len(r_subs)
    deg2_pairs = [(a, b) for a in range(kh) for b in range(a, kh)]
    pair_idx = {p: idx for idx, p in enumerate(deg2_pairs)}
    ncols = len(deg2_pairs) * num_c
    r1_subs = list(itertools.combinations(range(n_prime), r_e + 1))

    # Sparse GE for speed
    pivots = {}
    raw_rows = 0
    for u in range(n):
        for J in r1_subs:
            terms = []
            for pos in range(r_e + 1):
                I = J[:pos] + J[pos + 1 :]
                sign = 1 if (pos % 2 == 0) else (q - 1)
                terms.append((sub_idx[I], sign, J[pos]))
            for t in range(kh):
                cur = {}
                for i in range(kh):
                    a, b = (t, i) if t <= i else (i, t)
                    poff = pair_idx[(a, b)] * num_c
                    Aiu = As[i][u]
                    for cid, sign, jcol in terms:
                        val = Aiu[jcol]
                        if val:
                            col = poff + cid
                            nv = (cur.get(col, 0) + sign * val) % q
                            if nv:
                                cur[col] = nv
                            elif col in cur:
                                del cur[col]
                raw_rows += 1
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
    return len(pivots), raw_rows, ncols


def run_attack_9():
    print("\n=== ATTACK 9 (Dec-MinRank): Underdetermined vs Overdetermined b=2 Support-Minors Rank ===")
    q = 251
    rng = random.Random(9009)
    # Use o=4, n=12, K=6, r_e=3:
    #   n'=4: M2 = C(8,2)*4 = 112, raw_eq = 12*1*7 = 84 (UNDERDETERMINED!)
    #   n'=5: M2 = C(8,2)*10 = 280, raw_eq = 12*5*7 = 420, syz=78, A2=342 (OVERDETERMINED!)
    # Also test o=4, n=12, K=8, r_e=3 at n'=5:
    #   M2 = C(10,2)*10 = 450, raw_eq = 12*5*9 = 540, syz=78 -> A2 = 462 (JUST OVERDET!)
    #   and K=9, r_e=3 at n'=5:
    #   M2 = C(11,2)*10 = 550, raw_eq = 12*5*10 = 600, syz=78 -> A2 = 522 (UNDERDET WITH SYZYGIES!)
    for (o, K, r_e, n_prime) in [(4, 6, 3, 4), (4, 9, 3, 5), (4, 8, 3, 5), (4, 6, 3, 5)]:
        n = 3 * o
        Ms_b, _, _ = gen_bipss(o, K, q, rng, r_ratio=3)
        C_v, _, _ = gen_minrank_ct(Ms_b, r_e, q, rng)
        C_r = gen_uniform(n, 1, q, rng)[0]
        rv, raw, nc = sm_b2_rank(Ms_b, C_v, n_prime, r_e, q)
        rr, _, _ = sm_b2_rank(Ms_b, C_r, n_prime, r_e, q)
        syz = math.comb(n_prime, r_e + 2) * math.comb(n + 1, 2)
        a2_pred = raw - syz
        regime = "OVERDET" if a2_pred >= nc - 1 else "UNDERDET"
        flag = " <--- EARLY b=2 DISTINGUISHER!!" if (a2_pred < nc - 1 and rv != rr) else ""
        print(
            f"  o={o}, n={n}, K={K}, rE={r_e}, n'={n_prime} ({regime:8s}, raw={raw}, A2_pred={a2_pred}, M2={nc}): "
            f"valid_C rank={rv} (null={nc-rv}) vs rand_C rank={rr} (null={nc-rr}){flag}"
        )


# ============================================================================
# ATTACK 10: Gram/Normal Symmetrization & Trace Moments of M_0^{-1} C
# ============================================================================
def run_attack_10():
    print("\n=== ATTACK 10 (Both): Gram Symmetrization (M_i^T M_j) & Trace Moments of M_0^{-1} C ===")
    q = 251
    rng = random.Random(1010)
    o, K, r_e = 4, 8, 3
    n = 3 * o
    Ms_b, _, _ = gen_bipss(o, K, q, rng, r_ratio=3)
    Ms_u = gen_uniform(n, K, q, rng)

    def gram_span_dim(Ms):
        flat = lambda M: [M[i][j] for i in range(n) for j in range(n)]
        vecs = []
        for A in Ms:
            At = [[A[j][i] for j in range(n)] for i in range(n)]
            for B in Ms:
                vecs.append(flat(mat_mul(At, B, q)))
        return mat_rank(vecs, q)

    gb = gram_span_dim(Ms_b)
    gu = gram_span_dim(Ms_u)
    print(f"  dim span(M_i^T M_j) (o={o}, n={n}, K={K}): Bip={gb}/{n*n} vs Uni={gu}/{n*n}")

    # Test trace moments Tr((M_0^{-1} C)^k) for k=1..4 over 400 samples (valid vs random C)
    while True:
        inv0 = mat_inv(Ms_b[0], q)
        if inv0 is not None:
            break
    zeros_v = [0] * 4
    zeros_r = [0] * 4
    trials = 400
    for _ in range(trials):
        Cv, _, _ = gen_minrank_ct(Ms_b, r_e, q, rng)
        Cr = gen_uniform(n, 1, q, rng)[0]
        Av = mat_mul(inv0, Cv, q)
        Ar = mat_mul(inv0, Cr, q)
        Pv = Av
        Pr = Ar
        for k in range(4):
            tv = sum(Pv[i][i] for i in range(n)) % q
            tr = sum(Pr[i][i] for i in range(n)) % q
            if tv == 0:
                zeros_v[k] += 1
            if tr == 0:
                zeros_r[k] += 1
            if k < 3:
                Pv = mat_mul(Pv, Av, q)
                Pr = mat_mul(Pr, Ar, q)
    print(f"  Tr((M_0^-1 C)^k) == 0 counts over {trials} trials (expected ~{trials/q:.1f}):")
    print(f"    Valid C: {zeros_v} | Rand C: {zeros_r}")


# ============================================================================
# ATTACK 11: Partial 1-Row Annihilator Support-Minors (Zero-Guess Minor Elimination!)
# ============================================================================
def run_attack_11():
    print("\n=== ATTACK 11 (Dec-MinRank): Partial 1-Row Annihilator Support-Minors (Zero-Guess!) ===")
    q = 251
    for (o, K, r_e, n_prime, seed) in [(4, 8, 3, 6, 1101), (5, 10, 4, 8, 1102)]:
        n = 3 * o
        rng = random.Random(seed)
        Ms, _, _ = gen_bipss(o, K, q, rng, r_ratio=3)
        C, r_sec, E = gen_minrank_ct(Ms, r_e, q, rng)

        ba_basis = mat_right_nullspace([M[0][:] for M in Ms], q)
        da = len(ba_basis)
        c0_ba = [sum(C[0][j] * b[j] for j in range(n)) % q for b in ba_basis]
        piv = next(j for j in range(da) if c0_ba[j] != 0)
        inv_p = mod_inv(c0_ba[piv], q)
        b0 = [(x * inv_p) % q for x in ba_basis[piv]]
        cols = [b0]
        for j in range(da):
            if j == piv:
                continue
            f = c0_ba[j]
            cols.append([(ba_basis[j][r] - f * b0[r]) % q for r in range(n)])
        for idx in range(n_prime - da):
            e = [0] * n
            e[idx] = 1
            cols.append(e)
        B = [[cols[c][r] for c in range(n_prime)] for r in range(n)]
        Cp = mat_mul(C, B, q)
        Msp = [mat_mul(M, B, q) for M in Ms]
        Ep = mat_mul(E, B, q)
        assert Ep[0][0] == 1 and all(Ep[0][c] == 0 for c in range(1, da))
        assert all(M[0][c] == 0 for M in Msp for c in range(da))

        all_minors = list(itertools.combinations(range(n_prime), r_e))
        live_minors = [I for I in all_minors if not all(1 <= x < da for x in I)]
        m_idx = {I: i for i, I in enumerate(live_minors)}
        num_c = len(live_minors)
        ncols = (K + 1) * num_c

        pivots = {}
        subsets = list(itertools.combinations(range(n_prime), r_e + 1))
        for u in range(n):
            for J in subsets:
                if all(1 <= x < da for x in J):
                    continue
                cur = {}
                for pos in range(r_e + 1):
                    I = J[:pos] + J[pos + 1 :]
                    if I not in m_idx:
                        continue
                    mid = m_idx[I]
                    sign = 1 if (pos % 2 == 0) else (q - 1)
                    cj = J[pos]
                    v0 = (sign * Cp[u][cj]) % q
                    if v0:
                        cur[mid] = (cur.get(mid, 0) + v0) % q
                        if cur[mid] == 0:
                            del cur[mid]
                    for k in range(K):
                        vk = (q - (sign * Msp[k][u][cj]) % q) % q
                        if vk:
                            col = (k + 1) * num_c + mid
                            cur[col] = (cur.get(col, 0) + vk) % q
                            if cur[col] == 0:
                                del cur[col]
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
        rk = len(pivots)
        assert ncols - rk == 1
        fc = next(c for c in range(ncols) if c not in pivots)
        vec = [0] * ncols
        vec[fc] = 1
        for col in sorted(pivots.keys(), reverse=True):
            s_val = sum(pv * vec[c] for c, pv in pivots[col].items() if c != col) % q
            vec[col] = (q - s_val) % q
        pm = next(i for i in range(num_c) if vec[i] != 0)
        invc = mod_inv(vec[pm], q)
        r_rec = [(vec[(k + 1) * num_c + pm] * invc) % q for k in range(K)]
        assert r_rec == r_sec
        std_cols = (K + 1) * len(all_minors)
        print(
            f"  [VERIFIED BREAK] o={o}, n={n}, K={K}, rE={r_e}, da={da}, n'={n_prime}: "
            f"cols {std_cols} -> {ncols} ({len(all_minors)-num_c} zero minors dropped), exact r recovered!"
        )

    # Quantify impact on BiVine-Chal-31/37 and BiVine-KEM-128/192/256
    for name, n, K, rE, np in [
        ("BiVine-Chal-31", 30, 20, 6, 11),
        ("BiVine-Chal-37", 36, 24, 8, 14),
        ("BiVine-KEM-128", 156, 101, 40,  59),
        ("BiVine-KEM-192", 228, 152, 60,  88),
        ("BiVine-KEM-256", 306, 202, 82, 119),
    ]:
        da = n - K
        tot = math.comb(np, rE)
        if da - 1 >= np:
            print(
                f"  {name:14s} (n'={np:3d}, da-1={da-1:3d}): da-1 >= n' -> ALL {np} cols fit in B_a "
                f"(full r_E={rE} -> {rE-1} row-annihilator rank drop; accounted for in security_estimator.py!)"
            )
        else:
            dropped = math.comb(da - 1, rE)
            delta_bits = 2.0 * math.log2((tot - dropped) / tot)
            print(f"  {name:14s} (n'={np:3d}, da-1={da-1:3d}): dropped {dropped}/{tot} minors -> {delta_bits:+.5f} bits")


def main():
    print("=" * 80)
    print("DEEP PREDATOR CRYPTANALYSIS: Attacks 7-11 on Dec-BipSS & Dec-MinRank")
    print("=" * 80)
    run_attack_7()
    run_attack_8()
    run_attack_9()
    run_attack_10()
    run_attack_11()


if __name__ == "__main__":
    main()
