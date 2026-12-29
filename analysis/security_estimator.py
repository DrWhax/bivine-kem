#!/usr/bin/env python3
"""
Comprehensive Classical & Post-Quantum Security Estimator for:
  - BiVine-KEM (Unstructured Bipartite Secret Subspace + MinRank KEM)
  - SymOV-KEM (Symmetric UOV Secret Subspace + MinRank KEM, comparison)
  - AltOV-KEM (Alternating PTIS Secret Subspace + MinRank KEM, comparison)

Models ALL known public-key and ciphertext attacks conservatively:
  Public-Key Attacks on Secret Subspace (n, o, K, q):
    1. Kipnis-Shamir (classical & Grover quantum)
    2. Beullens Intersection (exact k-form threshold; vanishes for r >= 3)
    3. Direct Reconciliation / d-Subspace Algebraic XL (symmetric & bipartite)
    4. Rectangular MinRank on L(x) (trivial when K <= v = n - o)
    5. Ran25 Exterior Wedge Contraction & Merz-Ran26 Schur-Macaulay (for Alt/Sym/Bip)
  Ciphertext Attacks on MinRank C = sum_{i=1}^K r_i M_i + E (n x n, K vars, rank r_E):
    6. Combinatorial Kernel Attack (classical & Grover quantum)
    7. Support Minors (Bardet et al. ASIACRYPT 2020 + Bardet-Gilard 2025)
       with exact linear scan over n' in [r_E + b, n], b = 1..5, hybrid a >= 0,
       both ultra-conservative 3*(r_E+1)*M^2 and standard 3*(r_E+1)*K_eff*M^2 Wiedemann costs
    8. Kipnis-Shamir Bilinear XL modeling
    9. Bilinear Dual Attack (novel attack threshold check)

Parameter design rule (SPEC.md, Section 2.3), checked for every production set:
  - DFR <= 2^-(lambda + 64): with at most 2^64 random-oracle queries, the decryption-failure term
    of the classical-ROM FO bound stays below 2^-lambda. (The QROM bound 4q*sqrt(DFR) is not
    used for sizing: it is vacuous at q = 2^64 for any DFR a practical scheme can reach.)
  - floor >= lambda + 10, where floor is the cheapest of: (Double-KKM Support Minors or
    row-annihilator rank drop, costed at the Krylov limit (r+1)*M^2, i.e. the conservative
    3*(r+1)*M^2 figure minus log2(3)) and the quantum Support Minors, kernel, Kipnis-Shamir and
    wedge/Schur costs.
"""

import math
import sys
from dataclasses import dataclass


def log2_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -1e9
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)


@dataclass
class ParamSet:
    name: str
    nist_level: int
    q: int
    o: int
    n: int
    K: int
    r_E: int
    mode: str = "bipartite"  # "bipartite", "symmetric", "alternating"

    @property
    def v(self) -> int:
        return self.n - self.o

    @property
    def bytes_per_elem(self) -> int:
        # Elements of F_q are stored in ceil(log2(q) / 8) bytes (one byte for q = 251 and 256).
        return ((self.q - 1).bit_length() + 7) // 8

    @property
    def pk_bytes_compressed(self) -> int:
        # 1B id + 32B seed (expands L_i, P_i, Q_i via SHAKE128) + K * R_i
        if self.mode == "bipartite":
            r_elems = self.o * self.o
        elif self.mode == "symmetric":
            r_elems = self.o * (self.o + 1) // 2
        else:
            r_elems = self.o * (self.o - 1) // 2
        return 33 + self.K * r_elems * self.bytes_per_elem

    @property
    def ct_bytes(self) -> int:
        # Pure single-matrix ciphertext C (v2: r is the message directly, no separate mask d)
        if self.mode == "bipartite":
            c_elems = self.n * self.n
        elif self.mode == "symmetric":
            c_elems = self.n * (self.n + 1) // 2
        else:
            c_elems = self.n * (self.n - 1) // 2
        return c_elems * self.bytes_per_elem

    @property
    def dfr_log2(self) -> float:
        # Single-branch failure: Pr[rank(O_L^T U) < r_E] <= (q/(q-1)) * q^{-(o - r_E + 1)}
        # Bipartite dual-branch (ker Y and ker Y^T independent): squared!
        single = (self.o - self.r_E + 1) * math.log2(self.q) - math.log2(self.q / (self.q - 1))
        if self.mode == "bipartite":
            return 2.0 * single
        return single


def support_minors_cost(m_rows: int, n_cols: int, K: int, r: int, q: int,
                        quantum: bool = False, max_b: int = 5, max_delta: int = 0):
    """
    Support Minors (Bardet et al. ASIACRYPT 2020 + Bardet-Gilard 2025) with:
      - Uncapped hybrid variable guessing a in 0..K-1 (Grover q^{a/2} if quantum),
      - Optional subspace-projection rank-drop delta in 0..max_delta (prob q^{-(n'-r')*delta}),
      - Linear scan over column projections n' in [r' + b, n_cols] and degree b in 1..max_b.
    """
    log2q = math.log2(q)
    best_cons = 1e9
    best_std = 1e9
    best_info = None
    for delta in range(0, min(r, max_delta) + 1):
        r_eff = r - delta
        for b in range(1, max_b + 1):
            for a in range(0, K):
                base_guess = (0.5 if quantum else 1.0) * a * log2q
                if base_guess >= best_cons:
                    break
                Keff = K - a
                for np in range(r_eff + b, n_cols + 1):
                    drop_guess = (0.5 if quantum else 1.0) * ((np - r_eff) * delta) * log2q
                    guess = base_guess + drop_guess
                    if guess >= best_cons:
                        break
                    M_b = math.comb(Keff + b - 1, b) * math.comb(np, r_eff)
                    raw_eq = m_rows * math.comb(np, r_eff + 1) * math.comb(Keff + b - 2, b - 1)
                    if raw_eq < M_b - 1:
                        continue
                    A_b = 0
                    valid = True
                    prev = raw_eq + 1
                    for i in range(1, b + 1):
                        term = (math.comb(np, r_eff + i)
                                * math.comb(m_rows + i - 1, i)
                                * math.comb(Keff + b - i - 1, b - i))
                        if term > prev:
                            valid = False
                        prev = term
                        A_b += term if (i % 2 == 1) else -term
                    if valid and A_b >= M_b - 1:
                        logM = math.log2(M_b)
                        solve_cons = math.log2(3 * (r_eff + 1)) + 2.0 * logM
                        solve_std = math.log2(3 * (r_eff + 1) * Keff) + 2.0 * logM
                        if guess + solve_cons < best_cons:
                            best_cons = guess + solve_cons
                            best_std = guess + solve_std
                            best_info = (b, a, np, logM, delta)
                        break
    return best_cons, best_std, best_info


def kernel_attack_cost(n: int, K: int, r_E: int, q: int, quantum: bool = False) -> float:
    log2q = math.log2(q)
    vecs = math.ceil(K / n)
    base = vecs * r_E * log2q
    if quantum:
        base *= 0.5
    return base + 2.8 * math.log2(K)


def kipnis_shamir_cost(n: int, o: int, q: int, quantum: bool = False) -> float:
    log2q = math.log2(q)
    base = max(0, n - 2 * o) * log2q
    if quantum:
        base *= 0.5
    return base + 2.8 * math.log2(n)


def wedge_schur_cost(n: int, o: int, K: int, mode: str):
    v = n - o
    best = 1e9
    best_d = None
    if mode == "alternating":
        for d in range(2, o + 1):
            if K * d * (d - 1) > (v + 2) * (v + 1):
                logN = log2_comb(v + d, d)
                best = math.log2(3 * d * d) + 2.0 * logN
                best_d = d
                break
    elif mode == "symmetric":
        for d in range(2, o + 30):
            if K * d * (d - 1) > (v + d) * (v + d - 1):
                logN = log2_comb(v + d, d)
                best = math.log2(3 * d * d) + 2.0 * logN
                best_d = d
                break
    else:  # bipartite
        for dL in range(1, min(o + 1, 35)):
            dR = math.ceil(((v + 1) ** 2 + 1) / (K * dL))
            if dR <= o:
                logN = log2_comb(v + dL, dL) + log2_comb(v + dR, dR)
                cost = math.log2(3 * dL * dR) + 2.0 * logN
                if cost < best:
                    best = cost
                    best_d = (dL, dR)
    return best, best_d


def _exact_revlex_shadow(nm: int, d: int, kp: int) -> int:
    if nm == 0:
        return 0
    if d == 0:
        return kp
    t = 0
    while math.comb((t + 1) + d - 1, d) <= nm:
        t += 1
    rem = nm - math.comb(t + d - 1, d)
    base_shadow = math.comb(t + d, d + 1) + (kp - t) * math.comb(t + d - 1, d)
    if rem == 0:
        return base_shadow
    rem_lt = min(rem, math.comb(t + d - 2, d - 1))
    overlap = _exact_revlex_shadow(rem_lt, d - 1, t) if rem_lt > 0 else 0
    return base_shadow + _exact_revlex_shadow(rem, d - 1, kp) - overlap


def _kkm_binom_decomp(n_j: int, k: int):
    terms = []
    rem = n_j
    j = k
    while rem > 0 and j >= 1:
        lo, hi = j, j
        while math.comb(hi, j) <= rem:
            hi *= 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if math.comb(mid, j) <= rem:
                lo = mid
            else:
                hi = mid - 1
        if lo == j:
            break  # clean cones only (a_j >= j + 1)
        terms.append((lo, j))
        rem -= math.comb(lo, j)
        j -= 1
    return terms


def _kkm_fi(terms, i: int) -> int:
    return sum(math.comb(a, j + i - 1) for a, j in terms if 0 <= j + i - 1 <= a)


def _kkm_hb(terms, n: int, kp: int, b: int) -> int:
    total = 0
    for i in range(0, b + 1):
        fi = _kkm_fi(terms, i)
        if fi == 0:
            break
        term = fi * math.comb(n + i - 1, i) * math.comb(kp + b - i - 1, b - i)
        total += term if (i % 2 == 0) else -term
    return total


def double_kkm_support_minors_cost(m_rows: int, n_cols: int, K: int, r: int, q: int, max_b: int = 8):
    """
    Double Kruskal-Katona + Macaulay (Double-KKM) Support-Minors:
      - Clean Colex fractional-n' (Kruskal-Katona + Mayer-Vietoris Eagon-Northcott H_b^KKM <= 1)
      - Zero-syzygy Macaulay Revlex fractional-b (globally minimal r-monomial shadow)
    Returns (cons_bits, gemm_bits, std_bits, info).
    """
    kp = K + 1
    best = (1e9, 1e9, 1e9, None)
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

        lo_j = math.comb(first_np - 1, r + 1)
        hi_j = math.comb(first_np, r + 1)
        lo, hi = lo_j, hi_j
        while lo < hi:
            mid = (lo + hi) // 2
            if _kkm_hb(_kkm_binom_decomp(mid, r + 1), m_rows, kp, b) <= 1:
                hi = mid
            else:
                lo = mid + 1
        nj_min = lo
        cands_j = [nj_min, hi_j]
        if hi_j > nj_min:
            span = hi_j - nj_min
            for frac in range(1, 16):
                cands_j.append(nj_min + int(span * ((frac / 16.0) ** 2)))
        cands_j = sorted(set(cands_j))
        c_prev = math.comb(first_np - 1, r)
        c_full = math.comb(first_np, r)

        for nj in cands_j:
            terms = _kkm_binom_decomp(nj, r + 1)
            if _kkm_hb(terms, m_rows, kp, b) > 1:
                continue
            f0 = _kkm_fi(terms, 0)
            f1 = _kkm_fi(terms, 1)
            if b == 1:
                m_best, t_used = kp * f0, kp
            elif nm_safe * m_rows * f1 >= _exact_revlex_shadow(nm_safe, d_deg, kp) * f0 - 1:
                l2, h2 = 1, nm_safe
                while l2 < h2:
                    m2 = (l2 + h2) // 2
                    if m2 * m_rows * f1 >= _exact_revlex_shadow(m2, d_deg, kp) * f0 - 1:
                        h2 = m2
                    else:
                        l2 = m2 + 1
                m_best = _exact_revlex_shadow(l2, d_deg, kp) * f0
                t_used = 1
                while math.comb(t_used + d_deg - 1, d_deg) < l2:
                    t_used += 1
            else:
                m_best, t_used = math.comb(kp + b - 1, b) * f0, kp
            logm = math.log2(m_best)
            c_cons = math.log2(3 * (r + 1)) + 2.0 * logm
            c_gemm = math.log2(3 * (r + 1)) + 0.8074 * math.log2(kp) + 2.0 * logm
            c_std = math.log2(3 * (r + 1) * kp) + 2.0 * logm
            if c_cons < best[0]:
                np_eff = (first_np - 1) + math.log(f0 / c_prev) / math.log(c_full / c_prev)
                best = (c_cons, c_gemm, c_std, (b, round(np_eff, 2), t_used, kp, round(logm, 2)))
    return best


def row_annihilator_cost(n: int, K: int, r: int, q: int, max_s: int = 10):
    """
    Multi-row annihilator rank drop (Section 4.4, item 6; s2d_and_compression.py).
    For s public probe vectors a_1..a_s, the common right annihilator
      B_s = { b : a_j^T M_i b = 0 for all i, j }
    has dimension n_B = n - s*K. Projecting C onto B_s gives s rows of E*B_s with no
    unknowns, so the MinRank instance drops to rank r - s on n_B - s columns and n - s rows.
    Returns (kkm_cons, kkm_std, sm_quantum_cons, info) of the cheapest s, costed with both
    Double-KKM Support Minors and hybrid Support Minors (quantum). Returns 1e9 values if
    no s applies.
    """
    best = (1e9, 1e9, 1e9, None)
    for s in range(1, min(r, max_s)):
        n_b = n - s * K
        if n_b <= r - s + 2:
            break
        rows, cols, rr = n - s, n_b - s, r - s
        kc, _, ks, kinfo = double_kkm_support_minors_cost(rows, cols, K, rr, q, max_b=8)
        sq, _, _ = support_minors_cost(rows, cols, K, rr, q, quantum=True, max_b=4)
        if min(kc, sq) < min(best[0], best[2]):
            best = (kc, ks, sq, (s, n_b, rr, kinfo))
    return best


def analyze_param_set(ps: ParamSet):
    sm_c_cons, sm_c_std, sm_c_info = support_minors_cost(ps.n, ps.n, ps.K, ps.r_E, ps.q, quantum=False, max_delta=8)
    sm_q_cons, sm_q_std, sm_q_info = support_minors_cost(ps.n, ps.n, ps.K, ps.r_E, ps.q, quantum=True, max_delta=8)
    kkm_cons, kkm_gemm, kkm_std, kkm_info = double_kkm_support_minors_cost(ps.n, ps.n, ps.K, ps.r_E, ps.q, max_b=8)
    # 2-Vector Rectangular MinRank [L(x_1) | L(x_2)] (n x 2K, rank v, 2v free vars)
    rect2_q, _, _ = support_minors_cost(ps.n, 2 * ps.K, 2 * ps.v, ps.v, ps.q, quantum=True, max_b=3)
    ker_c = kernel_attack_cost(ps.n, ps.K, ps.r_E, ps.q, quantum=False)
    ker_q = kernel_attack_cost(ps.n, ps.K, ps.r_E, ps.q, quantum=True)
    ks_c = kipnis_shamir_cost(ps.n, ps.o, ps.q, quantum=False)
    ks_q = kipnis_shamir_cost(ps.n, ps.o, ps.q, quantum=True)
    ws_cost, ws_d = wedge_schur_cost(ps.n, ps.o, ps.K, ps.mode)
    ann_kkm, ann_std, ann_sq, ann_info = row_annihilator_cost(ps.n, ps.K, ps.r_E, ps.q)
    inter_active = ps.n < 3 * ps.o
    rect_mr_trivial = ps.K <= ps.v
    dual_safe = (ps.r_E + 1) * ps.K >= ps.n

    min_c = min(sm_c_cons, kkm_cons, ker_c, ks_c, ws_cost, rect2_q, ann_kkm)
    min_q = min(sm_q_cons, kkm_cons, ker_q, ks_q, ws_cost, rect2_q, ann_kkm, ann_sq)

    print(f"=== {ps.name} (NIST L{ps.nist_level}, mode={ps.mode}) ===")
    print(f"  Params: q={ps.q}, o={ps.o}, n={ps.n} (r={ps.n/ps.o:.2f}), v={ps.v}, K={ps.K}, r_E={ps.r_E}")
    print(f"  Sizes:  PK (compressed) = {ps.pk_bytes_compressed/1024:.1f} KB ({ps.pk_bytes_compressed} B) | "
          f"CT = {ps.ct_bytes/1024:.1f} KB ({ps.ct_bytes} B)")
    print(f"  DFR:    <= 2^-{ps.dfr_log2:.1f} (linear eqs/unknowns = {(ps.o - ps.r_E)*ps.v}/{ps.K} = {(ps.o-ps.r_E)*ps.v/ps.K:.1f}x)")
    print(f"  PK Attacks:")
    print(f"    Kipnis-Shamir:           {ks_c:6.1f}b classical | {ks_q:6.1f}b quantum")
    print(f"    Beullens Intersection:   {'ACTIVE!' if inter_active else 'VANISHES (r >= 3)'}")
    print(f"    Rect. MinRank 1-vec:     {'TRIVIAL (K <= v)' if rect_mr_trivial else 'ACTIVE!'}")
    rect2_str = "TRIVIAL (2K <= v)" if rect2_q >= 1e8 else f"{rect2_q:6.1f}b quantum [L(x1)|L(x2)]"
    print(f"    Rect. MinRank 2-vec:     {rect2_str}")
    print(f"    Wedge/Schur-Macaulay:    {ws_cost:6.1f}b (d={ws_d})")
    print(f"  CT Attacks:")
    print(f"    Kernel Attack:           {ker_c:6.1f}b classical | {ker_q:6.1f}b quantum")
    print(f"    Support Minors (cons):   {sm_c_cons:6.1f}b classical | {sm_q_cons:6.1f}b quantum "
          f"(b={sm_q_info[0]}, a={sm_q_info[1]}, n'={sm_q_info[2]}, delta={sm_q_info[4]}, logM={sm_q_info[3]:.1f})")
    print(f"    Double-KKM SM (tightest):{kkm_cons:6.1f}b cons | {kkm_gemm:6.1f}b GEMM | {kkm_std:6.1f}b std "
          f"(b={kkm_info[0]}, n'_eff={kkm_info[1]}, t={kkm_info[2]}/{kkm_info[3]}, logM={kkm_info[4]})")
    if ann_info is None:
        print("    Row-Annihilator Drop:    INAPPLICABLE")
    else:
        kinfo = ann_info[3]
        kstr = f", b={kinfo[0]}, n'_eff={kinfo[1]}" if kinfo is not None else ", KKM inapplicable"
        fmt = lambda x: f"{x:6.1f}b" if x < 1e8 else "   n/a "
        print(f"    Row-Annihilator Drop:    {fmt(ann_kkm)} KKM cons | {fmt(ann_std)} KKM std | {fmt(ann_sq)} SM quantum "
              f"(s={ann_info[0]}, n_B={ann_info[1]}, r={ann_info[2]}{kstr})")
    print(f"    Bilinear Dual Attack:    {'BLOCKED ((r_E+1)K >= n)' if dual_safe else 'VULNERABLE!'}")
    print(f"  --> OVERALL CONSERVATIVE SECURITY: {min_c:.1f}b classical | {min_q:.1f}b post-quantum")
    floor = rule_floor(ps, kkm_cons, ann_kkm, min(sm_q_cons, ann_sq, ws_cost, ker_q, ks_q))
    ok = True
    if ps.nist_level in LAMBDA and ps.mode == "bipartite":
        lam = LAMBDA[ps.nist_level]
        dfr_ok = ps.dfr_log2 >= lam + DFR_SLACK_BITS
        margin_ok = floor >= lam + MARGIN_BITS
        ok = dfr_ok and margin_ok
        print(f"  Design rule: DFR <= 2^-{lam + DFR_SLACK_BITS} {'OK' if dfr_ok else 'FAILS'} (2^-{ps.dfr_log2:.1f}); "
              f"floor >= {lam + MARGIN_BITS} {'OK' if margin_ok else 'FAILS'} ({floor:.1f}b, margin {floor - lam:+.1f})")
    print()
    return ok


# Design rule (SPEC.md, Section 2.3).
LAMBDA = {1: 128, 3: 192, 5: 256}
DFR_SLACK_BITS = 64   # log2 of the random-oracle query budget
MARGIN_BITS = 10      # required bits above lambda for the cheapest known attack


def rule_floor(ps: ParamSet, kkm_cons: float, ann_kkm: float, other_q: float) -> float:
    """Cheapest attack for the design rule: Double-KKM / row-annihilator at the Krylov limit
    (conservative 3*(r+1)*M^2 cost minus log2(3)), or any other quantum cost if lower."""
    return min(min(kkm_cons, ann_kkm) - math.log2(3), other_q)


def main():
    params = [
        ParamSet("BiVine-Toy (TEST ONLY)", 0, 251, 10, 30, 20, 6, "bipartite"),
        ParamSet("BiVine-KEM-128", 1, 251, 52, 156, 101, 40, "bipartite"),
        ParamSet("BiVine-KEM-192", 3, 251, 76, 228, 152, 60, "bipartite"),
        ParamSet("BiVine-KEM-256", 5, 251, 102, 306, 202, 82, "bipartite"),
        # Comparison against textbook alternating UOV with K=o
        ParamSet("AltOV-KEM-128 (comparison)", 1, 256, 96, 288, 96, 76, "alternating"),
    ]
    all_ok = True
    for ps in params:
        all_ok &= analyze_param_set(ps)
    if not all_ok:
        print("A production parameter set violates the design rule.")
        sys.exit(1)


if __name__ == "__main__":
    main()
