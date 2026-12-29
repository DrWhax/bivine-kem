"""F_251 vs F_256 at the same (o, n, K, r_E): every attack cost of `security_estimator.py`,
the design-rule floor, the DFR bound and the sizes. Table 1 of `analysis/f256_evaluation.md`."""
import sys, math, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # analysis/
from security_estimator import (support_minors_cost, double_kkm_support_minors_cost,
    row_annihilator_cost, kernel_attack_cost, kipnis_shamir_cost, wedge_schur_cost)

sets = [("new L1",52,156,101,40),("new L3",76,228,152,60),("new L5",102,306,202,82),("old L1",62,186,124,38)]
def dfr(q,o,rE):
    return 2*math.log2(q/(q-1)) - 2*(o-rE+1)*math.log2(q)
for name,o,n,K,rE in sets:
    for q in (251,256):
        t=time.time()
        kc,kg,ks,kinfo = double_kkm_support_minors_cost(n,n,K,rE,q,max_b=8)
        smq,smqs,sminfo = support_minors_cost(n,n,K,rE,q,quantum=True,max_b=5,max_delta=2)
        ann_kkm, ann_std, ann_sq, ann_info = row_annihilator_cost(n,K,rE,q)
        kerc = kernel_attack_cost(n,K,rE,q); kerq = kernel_attack_cost(n,K,rE,q,quantum=True)
        ksc = kipnis_shamir_cost(n,o,q); ksq = kipnis_shamir_cost(n,o,q,quantum=True)
        ws,wsd = wedge_schur_cost(n,o,K,"bipartite")
        floor = min(kc, ann_kkm) - math.log2(3)
        pk = 33 + K*o*o; ct = n*n
        print(f"{name} q={q}: DKKM cons={kc:.2f} std={ks:.2f} b={kinfo[0]} | SMhybQ={smq:.2f} a={sminfo[1]} | RowAnn KKM cons={ann_kkm:.2f} std={ann_std:.2f} SMq={ann_sq:.2f} s={ann_info[0] if ann_info else None} | "
              f"Ker C/Q={kerc:.1f}/{kerq:.1f} | KS C/Q={ksc:.1f}/{ksq:.1f} | Wedge={ws:.1f} {wsd} | floor={floor:.2f} | DFR=2^{dfr(q,o,rE):.1f} | pk={pk} ({pk/1024:.1f} KiB) ct={ct} ({ct/1024:.1f} KiB) [{time.time()-t:.1f}s]", flush=True)
