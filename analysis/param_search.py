"""Parameter search under the v3 design rule (SPEC.md, Section 2.3).

For each level lambda, gap o - r_E (which fixes the DFR) and attack margin, find the smallest
public key over o (with n = 3o) and K <= v = 2o such that every modeled attack costs at least
lambda + margin bits. The floor is the Krylov-limit cost of Double-KKM Support Minors or of the
row-annihilator drop, minus log2(3), or any cheaper modeled attack. Prints one table per gap rule:

  - ML-KEM-like DFR (gaps 8 / 10 / 10)
  - classical-ROM rule q * DFR <= 2^-lambda at q = 2^64 (gaps 12 / 16 / 20): the v3 sets, margin +10
  - QROM rule 4q * sqrt(DFR) <= 2^-lambda (gaps 24 / 32 / 40)

Paper Section 4.1 and SPEC.md Section 2.3 quote its output. It uses every core and takes
minutes to tens of minutes (37 min on a loaded 15-core M5 Pro); K is found by binary search,
which assumes the floor is monotone in K.
"""
import os, sys, math
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from security_estimator import (double_kkm_support_minors_cost, support_minors_cost,
    row_annihilator_cost, wedge_schur_cost, kernel_attack_cost, kipnis_shamir_cost)
Q = 256  # GF(2^8); v3.0 used 251 and found the same sets
L2Q = math.log2(Q)
def dfr_log2(o, rE):  # dual-branch bound, as in paper 3.2
    g = o - rE
    return 2 * math.log2(Q / (Q - 1)) - 2 * (g + 1) * L2Q
def floor_bits(o, K, rE):
    n = 3 * o
    kkm = double_kkm_support_minors_cost(n, n, K, rE, Q, max_b=8)[0]
    ann = row_annihilator_cost(n, K, rE, Q)
    floor = min(kkm, ann[0]) - math.log2(3)          # Krylov 1*(r+1)M^2 floor
    other = min(support_minors_cost(n, n, K, rE, Q, quantum=True, max_delta=8)[0], ann[2],
                wedge_schur_cost(n, o, K, "bipartite")[0],
                kernel_attack_cost(n, K, rE, Q, quantum=True),
                kipnis_shamir_cost(n, o, Q, quantum=True))
    return min(floor, other)
def best_for_o(args):
    o, g, target = args
    rE = o - g
    if rE < 4: return None
    v = 2 * o
    if floor_bits(o, v, rE) < target: return None
    lo, hi = max(rE + 2, o // 2), v           # smallest K with floor >= target (assume monotone)
    while lo < hi:
        mid = (lo + hi) // 2
        if floor_bits(o, mid, rE) >= target: hi = mid
        else: lo = mid + 1
    K = lo
    return (1 + 32 + K * o * o, o, K, rE, floor_bits(o, K, rE), 9 * o * o)
def search(lam, g, margin, orange):
    target = lam + margin
    with Pool(os.cpu_count()) as p:
        res = [r for r in p.map(best_for_o, [(o, g, target) for o in orange]) if r]
    return min(res) if res else None
if __name__ == "__main__":
    levels = {128: range(36, 80), 192: range(54, 115), 256: range(72, 150)}
    # gap rules: (label, {lam: gap})
    rules = [("ML-KEM-like DFR", {128: 8, 192: 10, 256: 10}),
             ("classical-ROM q*DFR<=2^-lam @2^64", {128: 12, 192: 16, 256: 20}),
             ("QROM 4q*sqrt(DFR)", {128: 24, 192: 32, 256: 40})]
    for label, gaps in rules:
        for margin in (5, 10, 15):
            row = []
            for lam in (128, 192, 256):
                r = search(lam, gaps[lam], margin, levels[lam])
                if r is None: row.append(f"L{lam}: none"); continue
                pk, o, K, rE, fl, ct = r
                row.append(f"L{lam}: (o={o},K={K},rE={rE}) pk={pk/1024:.1f}KB ct={ct/1024:.1f}KB floor={fl:.1f} DFR=2^{dfr_log2(o,rE):.0f}")
            print(f"[{label} | margin +{margin}]"); [print("   ", x) for x in row]; sys.stdout.flush()
