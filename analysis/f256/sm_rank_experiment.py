#!/usr/bin/env python3
"""Support Minors (b=1, b=2) Macaulay rank on toy BiVine instances over F_2, F_4, F_16, F_256
(char 2) vs F_251 and F_7 (odd). Compares a bipartite planted instance, a uniform-key instance
and the number of monomials (expected rank = #monomials - 1 for a unique solution)."""
import itertools, math, sys, time
import numpy as np

class Field:
    def __init__(self, q):
        self.q = q
        if q in (2, 4, 16, 256):
            m = q.bit_length() - 1
            poly = {1: 0b11, 2: 0b111, 4: 0b10011, 8: 0x11B}[m]
            self.char2 = True
            mul = np.zeros((q, q), dtype=np.uint8)
            for a in range(q):
                for b in range(q):
                    r = 0; x = a; y = b
                    while y:
                        if y & 1: r ^= x
                        y >>= 1; x <<= 1
                        if x & q: x ^= poly
                    mul[a, b] = r
            self.mul = mul
        else:
            self.char2 = False
            a = np.arange(q, dtype=np.int64)
            self.mul = ((a[:, None] * a[None, :]) % q).astype(np.uint8 if q <= 256 else np.int64)
        inv = np.zeros(q, dtype=np.int64)
        for a in range(1, q):
            inv[a] = int(np.nonzero(self.mul[a] == 1)[0][0])
        self.inv = inv
    def add(self, a, b):
        return (a ^ b) if self.char2 else ((a.astype(np.int64) + b) % self.q).astype(a.dtype)
    def sub(self, a, b):
        return (a ^ b) if self.char2 else ((a.astype(np.int64) - b) % self.q).astype(a.dtype)
    def neg(self, a):
        return a if self.char2 else ((-a.astype(np.int64)) % self.q).astype(a.dtype)
    def matmul(self, A, B):
        # small dense matmul via table lookups
        out = np.zeros((A.shape[0], B.shape[1]), dtype=np.uint8)
        for k in range(A.shape[1]):
            out = self.add(out, self.mul[A[:, k][:, None], B[k, :][None, :]])
        return out
    def rand(self, rng, shape):
        return rng.integers(0, self.q, size=shape, dtype=np.int64).astype(np.uint8)

def rank(F, M):
    M = M.copy()
    rows, cols = M.shape
    r = 0
    for c in range(cols):
        if r == rows: break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0: continue
        p = r + nz[0]
        if p != r: M[[r, p]] = M[[p, r]]
        inv = F.inv[M[r, c]]
        M[r, c:] = F.mul[inv, M[r, c:]]
        below = r + 1 + np.nonzero(M[r + 1:, c])[0]
        if len(below):
            f = M[below, c]
            M[np.ix_(below, np.arange(c, cols))] = F.sub(M[np.ix_(below, np.arange(c, cols))], F.mul[f[:, None], M[r, c:][None, :]])
        r += 1
    return r

def gen_instance(F, rng, o, K, rE, bipartite=True):
    n = 3 * o; v = 2 * o
    if bipartite:
        SL = F.rand(rng, (v, o)); SR = F.rand(rng, (v, o))
        Ms = []
        for _ in range(K):
            L = F.rand(rng, (v, v)); P = F.rand(rng, (v, o)); Qm = F.rand(rng, (o, v))
            tmp = F.add(F.matmul(SL.T.copy(), L), Qm)
            R = F.neg(F.add(F.matmul(tmp, SR), F.matmul(SL.T.copy(), P)))
            M = np.zeros((n, n), dtype=np.uint8)
            M[:v, :v] = L; M[:v, v:] = P; M[v:, :v] = Qm; M[v:, v:] = R
            Ms.append(M)
        # sanity: O_L^T M O_R == 0
        OL = np.vstack([SL, np.eye(o, dtype=np.uint8)]); OR = np.vstack([SR, np.eye(o, dtype=np.uint8)])
        for M in Ms[:2]:
            assert not F.matmul(F.matmul(OL.T.copy(), M), OR).any()
    else:
        Ms = [F.rand(rng, (n, n)) for _ in range(K)]
    r = F.rand(rng, (K,))
    U = F.rand(rng, (n, rE)); V = F.rand(rng, (n, rE))
    E = F.matmul(U, V.T.copy())
    C = E.copy()
    for i in range(K):
        C = F.add(C, F.mul[r[i], Ms[i]])
    return Ms, C

def sm_matrix(F, Ms, C, nprime, rE, b):
    """Homogeneous Support Minors: A_0 = -C, A_{k+1} = M_k; degree-b in x (x_0..x_K), columns (x-monomial, I)."""
    K = len(Ms); n = C.shape[0]; Kh = K + 1
    As = [F.neg(C[:, :nprime])] + [M[:, :nprime] for M in Ms]
    rsub = list(itertools.combinations(range(nprime), rE)); sidx = {I: i for i, I in enumerate(rsub)}
    monos = list(itertools.combinations_with_replacement(range(Kh), b)); midx = {m: i for i, m in enumerate(monos)}
    mults = list(itertools.combinations_with_replacement(range(Kh), b - 1))
    ncols = len(monos) * len(rsub)
    r1 = list(itertools.combinations(range(nprime), rE + 1))
    nrows = n * len(r1) * len(mults)
    Mat = np.zeros((nrows, ncols), dtype=np.uint8)
    row = 0
    minus1 = F.q - 1 if not F.char2 else 1
    for u in range(n):
        for J in r1:
            terms = []
            for pos in range(rE + 1):
                I = J[:pos] + J[pos + 1:]
                terms.append((sidx[I], 1 if pos % 2 == 0 else minus1, J[pos]))
            for mt in mults:
                for k in range(Kh):
                    mono = tuple(sorted(mt + (k,)))
                    base = midx[mono] * len(rsub)
                    for cid, sgn, jc in terms:
                        val = As[k][u, jc]
                        if val:
                            col = base + cid
                            Mat[row, col] = F.add(np.uint8(Mat[row, col]), F.mul[sgn, val])
                row += 1
    return Mat, ncols

def run(q, o, K, rE, nprime, b, seed):
    F = Field(q)
    out = {}
    for kind in ("bip", "uni"):
        rng = np.random.default_rng(seed + (0 if kind == "bip" else 7919))
        Ms, C = gen_instance(F, rng, o, K, rE, bipartite=(kind == "bip"))
        Mat, ncols = sm_matrix(F, Ms, C, nprime, rE, b)
        out[kind] = rank(F, Mat)
    return out, Mat.shape

if __name__ == "__main__":
    configs = [
        # (o, K, rE, n', b)
        (3, 6, 2, 9, 1),
        (4, 8, 3, 8, 1),
        (4, 8, 3, 9, 1),
        (3, 6, 2, 5, 2),
        (4, 8, 3, 6, 2),
    ]
    fields = [2, 4, 16, 256, 7, 251]
    for (o, K, rE, npr, b) in configs:
        print(f"--- o={o} n={3*o} K={K} r_E={rE} n'={npr} b={b}", flush=True)
        for q in fields:
            res = []
            t = time.time()
            for seed in (1, 2, 3):
                r, shape = run(q, o, K, rE, npr, b, 1000 * seed + q)
                res.append((r["bip"], r["uni"]))
            ncols = shape[1]
            print(f"  q={q:3d}: matrix {shape[0]}x{ncols} (#monomials={ncols}, generic unique-solution rank={ncols-1}) "
                  f"ranks bip/uni over 3 seeds: {res}  [{time.time()-t:.1f}s]", flush=True)
