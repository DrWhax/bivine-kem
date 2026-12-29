"""Weil descent of the level-1 instance from F_256 to F_16, F_4 and F_2: Double-KKM Support
Minors and kernel-attack cost of the descended instance (analysis/f256_evaluation.md, Section 3)."""
import sys, math, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # analysis/
from security_estimator import double_kkm_support_minors_cost, kernel_attack_cost
o,n,K,rE = 52,156,101,40
for (q,d) in [(256,1),(16,2),(4,4),(2,8)]:
    t=time.time()
    kc,_,ks,info = double_kkm_support_minors_cost(d*n, d*n, d*K, d*rE, q, max_b=4)
    ker = kernel_attack_cost(d*n, d*K, d*rE, q)
    print(f"descent to F_{q}: instance ({d*n}x{d*n}, K={d*K}, r={d*rE}): Double-KKM cons {kc:.1f} bits (b={info[0] if info else None}), kernel {ker:.1f} bits [{time.time()-t:.0f}s]", flush=True)
