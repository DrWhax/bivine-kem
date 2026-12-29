"""Extra b = 2 runs of `sm_rank_experiment.py`: more seeds per field, to compare the Macaulay
rank of planted bipartite and uniform instances in characteristic 2 and odd characteristic."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sm_rank_experiment import run  # noqa: E402
import time
for q in (2, 4, 16, 256, 251):
    t=time.time(); res=[]
    nseeds = 10 if q in (2,4) else 6
    for seed in range(10, 10+nseeds):
        r, shape = run(q, 4, 8, 3, 6, 2, 1000*seed+q)
        res.append((r['bip'], r['uni']))
    print(f"q={q}: b=2 (o=4,K=8,r=3,n'=6, 900 monomials) bip/uni ranks: {res} [{time.time()-t:.0f}s]", flush=True)
