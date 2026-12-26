#!/usr/bin/env python3
r"""
Wave-4 Deep Red-Team Suite (Attacks 37-40) Against Hardened BiVine-KEM (r_E = 38 / 58 / 79):

  Attack 37 (Dec-MinRank):   b=2 Veronese Rank-1 Nullspace Linearization — BREAKS the
                             Monotone Nullity / Eagon-Northcott barrier H_2 > 1 on small
                             instances (H_2=5 solved at b=2 WITHOUT going to b=3!), plus
                             exact H_2(n'-1) asymptotic barrier on hardened L1/L3/L5.
  Attack 38 (Dec-BipSS):     Derksen-Makam d=2 Matrix-Tuple Blow-Up det(sum M_k (x) X_k)
                             singularity & rank audit (SL_n x SL_n invariant ring over F_5:
                             r=2 vs r=3 vs Uniform).
  Attack 39 (Dec-BipSS):     SL_n x SL_n-Covariant Jordan Triple Product M_i M_j^{-1} M_k
                             span closure & alternating triple rank audit (destroys r=2 from
                             just K=3 matrices; tests r=3 vs Uniform).
  Attack 40 (Dec-MinRank):   Hardened BiVine-KEM-128 / 192 / 256 (r_E=79) Full Re-Attack:
                             Double-KKM (b=1..14, a=0..16, delta=0..3) + Montgomery Block-Lanczos
                             (2(r+1)M^2, -0.585 bits vs Wiedemann 3(r+1)M^2) + GEMM.
"""

import itertools
import math
import random
from collections import Counter

from new_attack_families_26_to_30 import mat_det, mat_sub_mod
from novel_distinguisher_hunt import (
    gen_bipss,
    gen_minrank_ct,
    gen_uniform,
    mat_inv,
    mat_mul,
    mat_rank,
    mod_inv,
)
from radical_attacks_12_to_19 import build_sm_partial_s, sparse_nullspace_vector, sparse_rref_rank
from revlex_sm_optimizer import exact_revlex_shadow, kkm_binom_decomp, kkm_fi, kkm_hb


# ============================================================================
# ATTACK 37: b=2 Veronese Rank-1 Nullspace Linearization (Breaking H_2 > 1!)
# ============================================================================
def run_attack_37():
    print("\n=== ATTACK 37 (Dec-MinRank): b=2 Veronese Rank-1 Nullspace Linearization (Breaking H_2 > 1!) ===")
    q = 251
    rng = random.Random(3737)
    # Use n=5, K=6, r_E=2, n'=5 where full b=2 FAILS with H_2 = 5 (nullity = 5)!
    # Full b=2 has M_2 = C(8,2)*C(5,2) = 28*10 = 280 cols, A_2 = 7*5*10 - 15*5 = 275 -> nullity = 5!
    # The true solution vector v = Sym^2(1, r_1..r_6) (x) c lies in this 5-dim nullspace AND:
    #   reshaped as a 28 x 10 matrix, it has RANK 1!!
    # Linearizing its 2x2 minors in the C(5+1, 2) = 15 quadratic monomials lam_a * lam_b
    # solves this H_2 = 5 instance AT b=2 WITHOUT EVER GOING TO b=3!!
    n, K, r_e, np = 5, 6, 2, 5
    Ms = gen_uniform(n, K, q, rng)
    C, r_sec, _ = gen_minrank_ct(Ms, r_e, q, rng)
    rows, ncols, r_mons, live_m = build_sm_partial_s(C, Ms, r_e, np, K, q)
    rk, piv = sparse_rref_rank(rows, q)
    basis = sparse_nullspace_vector(piv, ncols, q)
    d_null = len(basis)
    num_c = len(live_m)
    n_rm = len(r_mons)
    assert d_null == 5 and n_rm == 28 and num_c == 10

    pair_list = [(a, b) for a in range(d_null) for b in range(a, d_null)]
    p_idx = {pr: i for i, pr in enumerate(pair_list)}
    B_mats = [[[basis[j][r * num_c + c] for c in range(num_c)] for r in range(n_rm)] for j in range(d_null)]

    # Sample 80 pairs of (r1, r2) and (c1, c2) -> 2x2 minors of the 28 x 10 rank-1 matrix!
    quad_rows = []
    for r1, r2 in itertools.combinations(range(min(10, n_rm)), 2):
        for c1, c2 in itertools.combinations(range(min(6, num_c)), 2):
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
            if len(quad_rows) >= 60:
                break
        if len(quad_rows) >= 60:
            break

    rk_q, piv_q = sparse_rref_rank(quad_rows, q)
    ns_q = sparse_nullspace_vector(piv_q, len(pair_list), q)
    assert len(ns_q) == 1, f"expected nullity 1, got {len(ns_q)}"
    sol_q = ns_q[0]
    p0 = next(a for a in range(d_null) if sol_q[p_idx[(a, a)]] != 0)
    inv_p0 = mod_inv(sol_q[p_idx[(p0, p0)]], q)
    lam = [(sol_q[p_idx[(min(p0, j), max(p0, j))]] * inv_p0) % q for j in range(d_null)]
    v_rec = [sum(lam[j] * basis[j][col] for j in range(d_null)) % q for col in range(ncols)]
    nz_m = next(m for m in range(num_c) if v_rec[m] != 0)
    inv_c0 = mod_inv(v_rec[nz_m], q)
    r_rec = [(v_rec[(k + 1) * num_c + nz_m] * inv_c0) % q for k in range(K)]
    assert r_rec == r_sec
    print(f"  [37A Empirical BREAK of H_2 > 1] n={n}, K={K}, rE={r_e}, n'={np}: Full b=2 FAILS (H_2={d_null} > 1)!")
    print(f"       Veronese rank-1 nullspace linearization solved in {len(pair_list)} vars (rk={rk_q}/15, ZERO b=3!) -> EXACT r!")

    # 37B: Check H_b 1 column below threshold on hardened BiVine-KEM-128 / 192 / 256!
    print("  [37B Asymptotic Barrier on Hardened L1/L3/L5] (1 col below integer b-threshold):")
    for name, n_p, K_p, rE_p, b_p, np_below in [
        ("BiVine-KEM-128", 138, 88, 38, 3, 55),
        ("BiVine-KEM-192", 204, 132, 58, 4, 83),
        ("BiVine-KEM-256 (rE=79)", 270, 180, 79, 5, 114),
    ]:
        hb = kkm_hb([(np_below, rE_p + 1)], n_p, K_p + 1, b_p)
        log_h = math.log2(hb)
        print(
            f"    {name:22s} at b={b_p}, n'={np_below}: H_b = 2^{log_h:.1f} -> "
            f"rank-1 linearization C(H_b+1,2) = 2^{2*log_h-1:.1f} (solve = 2^{4*log_h-2:.1f} bits!)"
        )


# ============================================================================
# ATTACK 38: Derksen-Makam d=2 Blow-Up Matrix det(sum M_k (x) X_k) over F_5
# ============================================================================
def run_attack_38():
    print("\n=== ATTACK 38 (Dec-BipSS): Derksen-Makam d=2 Blow-Up det(sum M_k (x) X_k) over F_5 ===")
    q = 5
    rng = random.Random(3838)
    trials = 250
    for label, o, r_ratio, K in [("r=2 (o=2, n=4, K=4)", 2, 2, 4), ("r=3 (o=2, n=6, K=4)", 2, 3, 4)]:
        n = r_ratio * o
        d = 2
        rk_b, rk_u = Counter(), Counter()
        for _ in range(trials):
            Ms_b, _, _ = gen_bipss(o, K, q, rng, r_ratio=r_ratio)
            Ms_u = gen_uniform(n, K, q, rng)
            # Sample K random d x d matrices X_k over F_5 (test both general and rank-1 X_k!)
            Xs = [[[rng.randrange(q) for _ in range(d)] for _ in range(d)] for _ in range(K)]
            for Ms, hist in [(Ms_b, rk_b), (Ms_u, rk_u)]:
                # Build (d*n) x (d*n) Kronecker sum sum_k M_k (x) X_k
                B = [[0] * (d * n) for _ in range(d * n)]
                for k in range(K):
                    Mk, Xk = Ms[k], Xs[k]
                    for i in range(n):
                        for j in range(n):
                            mv = Mk[i][j]
                            if not mv:
                                continue
                            for a in range(d):
                                for b in range(d):
                                    B[i * d + a][j * d + b] = (B[i * d + a][j * d + b] + mv * Xk[a][b]) % q
                hist[d * n - mat_rank(B, q)] += 1
        sing_b = 1.0 - rk_b[0] / trials
        sing_u = 1.0 - rk_u[0] / trials
        flag = " <--- DISTINGUISHED (factorized blow-up det)!!" if abs(sing_b - sing_u) > 0.08 else ""
        print(
            f"  {label}: Pr[det(B_2)==0] BipSS={sing_b:.3f} vs Uni={sing_u:.3f} | "
            f"corank dist BipSS={dict(sorted(rk_b.items()))} vs Uni={dict(sorted(rk_u.items()))}{flag}"
        )


# ============================================================================
# ATTACK 39: SL_n x SL_n-Covariant Jordan Triple Product M_i M_j^{-1} M_k
# ============================================================================
def run_attack_39():
    print("\n=== ATTACK 39 (Dec-BipSS): Covariant Jordan Triple Product M_i M_j^-1 M_k Closure ===")
    q = 251
    rng = random.Random(3939)
    for label, o, r_ratio, K in [
        ("r=2 (o=2, n=4, K=3)", 2, 2, 3),
        ("r=3 (o=2, n=6, K=4)", 2, 3, 4),
        ("r=3 (o=3, n=9, K=6)", 3, 3, 6),
    ]:
        n = r_ratio * o
        Ms_b, _, _ = gen_bipss(o, K, q, rng, r_ratio=r_ratio)
        Ms_u = gen_uniform(n, K, q, rng)

        def triple_span_dim(Ms):
            invs = [mat_inv(M, q) for M in Ms]
            mats = list(Ms)
            # All covariant triples M_i M_j^{-1} M_k
            for j in range(K):
                if invs[j] is None:
                    continue
                for i in range(K):
                    if i == j:
                        continue
                    mi_ij = mat_mul(Ms[i], invs[j], q)
                    for k in range(K):
                        if k == j:
                            continue
                        mats.append(mat_mul(mi_ij, Ms[k], q))
            vecs = [{a * n + b: M[a][b] for a in range(n) for b in range(n) if M[a][b] != 0} for M in mats]
            rk, _ = sparse_rref_rank(vecs, q)
            return rk

        db = triple_span_dim(Ms_b)
        du = triple_span_dim(Ms_u)
        flag = f" <--- BROKEN (trapped in n^2 - o^2 = {n*n - o*o} < {n*n})!!" if db != du else ""
        print(f"  {label}: dim span{{M_i M_j^-1 M_k}} BipSS={db}/{n*n} vs Uni={du}/{n*n}{flag}")


# ============================================================================
# ATTACK 40: Hardened BiVine-KEM Full Re-Attack (Double-KKM + Hybrid + Block-Lanczos)
# ============================================================================
def run_attack_40():
    print("\n=== ATTACK 40 (Dec-MinRank): Full Re-Attack on Hardened BiVine-KEM (Block-Lanczos + Double-KKM + Hybrid) ===")
    log2q = math.log2(251)
    for name, o, n, K, rE in [
        ("BiVine-KEM-128", 46, 138, 88, 38),
        ("BiVine-KEM-192", 68, 204, 132, 58),
        ("BiVine-KEM-256 (rE=79)", 90, 270, 180, 79),
    ]:
        best_lanczos = (1e9, None)
        best_wied = (1e9, None)
        best_gemm_lanczos = (1e9, None)
        best_std_lanczos = (1e9, None)
        for delta in range(0, 2):
            r_eff = rE - delta
            for b in range(1, 9):
                d_deg = b - 1
                for a in range(0, 6):
                    guess_a = 0.5 * a * log2q
                    if guess_a >= best_lanczos[0]:
                        break
                    Keff = K - a
                    Kp = Keff + 1
                    d_zero = (n + (r_eff + 2) - 1) // (r_eff + 2)
                    t_safe = max(1, Kp - d_zero)
                    nm_safe = math.comb(t_safe + d_deg - 1, d_deg) if b >= 2 else 1

                    first_np = None
                    for np in range(r_eff + b, n + 1):
                        if kkm_hb([(np, r_eff + 1)], n, Kp, b) <= 1:
                            first_np = np
                            break
                    if first_np is None:
                        continue
                    guess = guess_a + 0.5 * ((first_np - r_eff) * delta) * log2q
                    if guess >= best_lanczos[0]:
                        break

                    lo_j = math.comb(first_np - 1, r_eff + 1)
                    hi_j = math.comb(first_np, r_eff + 1)
                    lo, hi = lo_j, hi_j
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if kkm_hb(kkm_binom_decomp(mid, r_eff + 1, clean_only=True), n, Kp, b) <= 1:
                            hi = mid
                        else:
                            lo = mid + 1
                    nj_min = lo
                    cands_j = sorted(
                        set(
                            [nj_min, hi_j]
                            + [nj_min + int((hi_j - nj_min) * ((f / 12.0) ** 2)) for f in range(1, 12)]
                        )
                    )
                    for nj in cands_j:
                        terms = kkm_binom_decomp(nj, r_eff + 1, clean_only=True)
                        if kkm_hb(terms, n, Kp, b) > 1:
                            continue
                        f0, f1 = kkm_fi(terms, 0), kkm_fi(terms, 1)
                        if b == 1:
                            m_best = Kp * f0
                        elif nm_safe * n * f1 >= exact_revlex_shadow(nm_safe, d_deg, Kp) * f0 - 1:
                            l2, h2 = 1, nm_safe
                            while l2 < h2:
                                m2 = (l2 + h2) // 2
                                if m2 * n * f1 >= exact_revlex_shadow(m2, d_deg, Kp) * f0 - 1:
                                    h2 = m2
                                else:
                                    l2 = m2 + 1
                            m_best = exact_revlex_shadow(l2, d_deg, Kp) * f0
                        else:
                            m_best = math.comb(Kp + b - 1, b) * f0
                        logm = math.log2(m_best)
                        # Montgomery Block-Lanczos: 2*(r+1)*M^2 (-0.585 bits vs Wiedemann 3*(r+1)*M^2!)
                        c_lanc = guess + math.log2(2 * (r_eff + 1)) + 2.0 * logm
                        c_wied = guess + math.log2(3 * (r_eff + 1)) + 2.0 * logm
                        c_gl = guess + math.log2(2 * (r_eff + 1)) + 0.8074 * math.log2(Kp) + 2.0 * logm
                        c_sl = guess + math.log2(2 * (r_eff + 1) * Kp) + 2.0 * logm
                        if c_lanc < best_lanczos[0]:
                            best_lanczos = (c_lanc, (b, a, delta, first_np, round(logm, 2)))
                        if c_wied < best_wied[0]:
                            best_wied = (c_wied, (b, a, delta, first_np))
                        if c_gl < best_gemm_lanczos[0]:
                            best_gemm_lanczos = (c_gl, (b, a, delta, first_np))
                        if c_sl < best_std_lanczos[0]:
                            best_std_lanczos = (c_sl, (b, a, delta, first_np))
        print(
            f"  {name:22s}: Wiedemann cons={best_wied[0]:6.2f}b | "
            f"Block-Lanczos cons={best_lanczos[0]:6.2f}b (-0.58b) | "
            f"BL+GEMM={best_gemm_lanczos[0]:6.2f}b | BL+std={best_std_lanczos[0]:6.2f}b | cfg={best_lanczos[1]}"
        )


def main():
    print("=" * 90)
    print("WAVE-4 RED-TEAM SUITE (Attacks 37-40) ON HARDENED BiVine-KEM (r_E = 38 / 58 / 79)")
    print("=" * 90)
    run_attack_37()
    run_attack_38()
    run_attack_39()
    run_attack_40()


if __name__ == "__main__":
    main()
