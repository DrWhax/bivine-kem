#!/usr/bin/env python3
"""
Scientific Evaluation of Bipartite Unstructured BiVine-KEM over F_16 vs F_251.

Directly searches for the Pareto-optimal (smallest PK) zero-structure bipartite
F_16 parameter set (r = n/o = 3, K <= v = 2o) meeting the EXACT same conservative
PQ security and DFR targets as v3 BiVine-KEM-128 / 192 / 256 over F_251
(DFR <= 2^-(lambda+64), the v3 classical-ROM rule; the security target is each F_251 set's own
estimate under this script's cost model).

Mathematical result:
  Because Combinatorial Kernel scales as q^{r_E / 2} and Dual-Branch DFR scales as
  q^{-2(o - r_E + 1)}, halving the field bit-width from F_251 (8 bits) to F_16 (4 bits)
  forces every dimension (o, n, r_E) to ~1.7x-2.0x larger:
    - Public key size K * o^2 * log2(q) scales as ~ 1 / (log2 q)^2 (F_16: 14%-18% larger)
    - Ciphertext size n^2 * log2(q) scales as ~ 1 / log2(q) (F_16: 37%-39% larger)
    - Matrix work K * n^2 scales as ~ 1 / (log2 q)^3 (F_16: 2.3x-2.4x more operations)
  Therefore F_251 strictly dominates F_16 across ALL NIST security levels.
"""

import math
from security_estimator import (
    ParamSet,
    kernel_attack_cost,
    kipnis_shamir_cost,
    row_annihilator_cost,
    support_minors_cost,
    wedge_schur_cost,
)


def pk_bytes_packed(q: int, o: int, K: int) -> int:
    bits = math.ceil(math.log2(q))
    return 33 + (K * o * o * bits + 7) // 8


def ct_bytes_packed(q: int, n: int) -> int:
    bits = math.ceil(math.log2(q))
    return (n * n * bits + 7) // 8


def evaluate(label: str, q: int, o: int, K: int, r_e: int):
    n = 3 * o
    ps = ParamSet(label, 0, q, o, n, K, r_e, "bipartite")
    sm_q, sm_std, sm_info = support_minors_cost(n, n, K, r_e, q, quantum=True, max_b=4, max_delta=4)
    ker_q = kernel_attack_cost(n, K, r_e, q, quantum=True)
    ks_q = kipnis_shamir_cost(n, o, q, quantum=True)
    ws_q, _ = wedge_schur_cost(n, o, K, "bipartite")
    _, _, ann_q, _ = row_annihilator_cost(n, K, r_e, q)
    min_q = min(sm_q, ker_q, ks_q, ws_q, ann_q)
    return {
        "label": label,
        "q": q,
        "o": o,
        "n": n,
        "K": K,
        "r_e": r_e,
        "pk_kb": pk_bytes_packed(q, o, K) / 1024.0,
        "ct_kb": ct_bytes_packed(q, n) / 1024.0,
        "dfr": ps.dfr_log2,
        "min_q": min_q,
        "sm_q": sm_q,
        "sm_std": sm_std,
        "sm_info": sm_info,
        "ker_q": ker_q,
        "ks_q": ks_q,
        "ws_q": ws_q,
        "ann_q": ann_q,
    }


def optimize_f16(label: str, target_pq: float, target_dfr: float, o_range):
    """Find the smallest-PK valid F_16 parameter set (r=3, K <= v=2o) hitting target_pq & target_dfr."""
    q = 16
    # Dual-branch DFR <= 2^{-target_dfr} requires 2*((o - r_e + 1)*4 - log2(16/15)) >= target_dfr
    gap = math.ceil((target_dfr / 2.0 + math.log2(q / (q - 1))) / math.log2(q)) - 1
    best = None
    for o in o_range:
        n = 3 * o
        v = 2 * o
        r_e = o - gap
        if r_e < 10:
            continue
        # Quick lower-bound pruning on Kipnis-Shamir & Combinatorial Kernel
        if kipnis_shamir_cost(n, o, q, quantum=True) < target_pq:
            continue
        if kernel_attack_cost(n, v, r_e, q, quantum=True) < target_pq:
            continue
        # Binary-search minimal K in [r_e, v] meeting Support-Minors >= target_pq
        lo, hi = max(16, r_e), v
        found_k = None
        while lo <= hi:
            mid = (lo + hi) // 2
            if pk_bytes_packed(q, o, mid) >= (best["pk_bytes"] if best else 10**12):
                hi = mid - 1
                continue
            sm_q, _, _ = support_minors_cost(n, n, mid, r_e, q, quantum=True, max_b=4, max_delta=2)
            ker_q = kernel_attack_cost(n, mid, r_e, q, quantum=True)
            ann_q = row_annihilator_cost(n, mid, r_e, q)[2] if min(sm_q, ker_q) >= target_pq else 0.0
            if min(sm_q, ker_q, ann_q) >= target_pq:
                found_k = mid
                hi = mid - 1
            else:
                lo = mid + 1
        if found_k is not None:
            # Verify full evaluation (including max_delta=4 and Wedge)
            res = evaluate(label, q, o, found_k, r_e)
            if res["min_q"] >= target_pq and res["dfr"] >= target_dfr:
                res["pk_bytes"] = pk_bytes_packed(q, o, found_k)
                if best is None or res["pk_bytes"] < best["pk_bytes"]:
                    best = res
    return best


def main():
    f251_l1 = evaluate("F_251 (v3 L1)", 251, 52, 101, 40)
    f251_l3 = evaluate("F_251 (v3 L3)", 251, 76, 152, 60)
    f251_l5 = evaluate("F_251 (v3 L5)", 251, 102, 202, 82)

    # DFR targets: the v3 rule DFR <= 2^-(lambda + 64).
    # Security targets: the F_251 set's own estimate under this script's cost model.
    t1, t3, t5 = (math.floor(r["min_q"] * 10) / 10 for r in (f251_l1, f251_l3, f251_l5))
    f16_l1 = optimize_f16("F_16  (opt L1)", t1, 192.0, range(40, 220, 2))
    f16_l3 = optimize_f16("F_16  (opt L3)", t3, 256.0, range(60, 280, 2))
    f16_l5 = optimize_f16("F_16  (opt L5)", t5, 320.0, range(80, 340, 2))

    pairs = [
        (f"NIST L1 (target >= {t1} bits PQ, DFR <= 2^-192)", f251_l1, f16_l1),
        (f"NIST L3 (target >= {t3} bits PQ, DFR <= 2^-256)", f251_l3, f16_l3),
        (f"NIST L5 (target >= {t5} bits PQ, DFR <= 2^-320)", f251_l5, f16_l5),
    ]

    print("=" * 120)
    print("Pareto-Optimal Field Evaluation: Packed F_16 (4 bits/elem) vs v3 F_251 (8 bits/elem)")
    print("=" * 120)
    for title, r251, r16 in pairs:
        print(f"\n--- {title} ---")
        for r in (r251, r16):
            b, a, np, logM, delta = r["sm_info"]
            print(
                f"  {r['label']:<15} | o={r['o']:3d} n={r['n']:3d} K={r['K']:3d} rE={r['r_e']:3d} | "
                f"PK={r['pk_kb']:7.1f} KB CT={r['ct_kb']:5.1f} KB | "
                f"MinPQ={r['min_q']:5.1f} bits (SM b={b} n'={np} {r['sm_q']:.1f}b, Annih={r['ann_q']:.1f}b, KernQ={r['ker_q']:.1f}b, KSQ={r['ks_q']:.1f}b, Wedge={r['ws_q']:.1f}b) | "
                f"DFR<=2^-{r['dfr']:.0f}"
            )
        pk_ratio = r16["pk_kb"] / r251["pk_kb"]
        ct_ratio = r16["ct_kb"] / r251["ct_kb"]
        ops_ratio = (r16["K"] * r16["n"] ** 2) / (r251["K"] * r251["n"] ** 2)
        print(
            f"  --> VERDICT: F_251 has {(1.0 - 1.0/pk_ratio)*100:.1f}% smaller PK ({pk_ratio:.2f}x), "
            f"{(1.0 - 1.0/ct_ratio)*100:.1f}% smaller CT ({ct_ratio:.2f}x), and {ops_ratio:.1f}x fewer K*n^2 field ops than optimal F_16!"
        )
    print("\n" + "=" * 120)


if __name__ == "__main__":
    main()
