#!/usr/bin/env python3
"""Finite fields and exact linear algebra for the analysis scripts: GF(p) and GF(2^m).

`GF(q)` returns a field object. Elements are Python ints in [0, q).

* GF(p), p prime: the same `% p` arithmetic the existing scripts use, so every result over
  F_251 is identical to theirs (same values, same random draws through `F.rand(rng)`, which is
  `rng.randrange(q)`).
* GF(2^m): an element is the bit vector of its coefficients in F_2[x]/(poly). Addition is XOR;
  multiplication is carry-less multiplication reduced mod `poly`. GF(2^8) uses the AES
  polynomial 0x11B = x^8 + x^4 + x^3 + x + 1. Products come from a precomputed table: this is
  analysis code and is not constant time.

The module-level functions (matrices as lists of rows, polynomials as coefficient lists from
the constant term up) take the field as their first argument. `rank_np` is an optional numpy
path for large matrices; everything else is pure Python, like the CI scripts.

Run `python3 fields.py` for a self-test (field axioms, FIPS-197 products, linear algebra and
factorisation checks over GF(251), GF(256), GF(16), GF(4) and GF(2)).
"""

from __future__ import annotations

import itertools
import random
from typing import List, Optional, Tuple

# Irreducible polynomials for GF(2^m). 0x11B is the AES polynomial; the others are the
# usual low-weight choices (all fields of one order are isomorphic, so the choice does not
# affect ranks, factor degrees or any other structural quantity).
DEFAULT_POLYS = {1: 0b11, 2: 0b111, 3: 0b1011, 4: 0b10011, 5: 0b100101,
                 6: 0b1000011, 7: 0b10000011, 8: 0x11B}


def _is_prime(p: int) -> bool:
    if p < 2:
        return False
    i = 2
    while i * i <= p:
        if p % i == 0:
            return False
        i += 1
    return True


def clmul_mod(a: int, b: int, poly: int, m: int) -> int:
    """Carry-less product a*b reduced mod poly (degree m)."""
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if (a >> m) & 1:
            a ^= poly
    return r


def _gf2_poly_irreducible(poly: int) -> bool:
    """Irreducibility of a binary polynomial by trial division (small degrees only)."""
    m = poly.bit_length() - 1

    def pmod(a: int, b: int) -> int:
        db = b.bit_length() - 1
        while a and a.bit_length() - 1 >= db:
            a ^= b << (a.bit_length() - 1 - db)
        return a

    for d in range(1, m // 2 + 1):
        for f in range(1 << d, 1 << (d + 1)):
            if pmod(poly, f) == 0:
                return False
    return True


class PrimeField:
    """GF(p) with the plain `% p` arithmetic of the existing analysis scripts."""

    is_binary = False

    def __init__(self, p: int):
        if not _is_prime(p):
            raise ValueError(f"{p} is not prime")
        self.q = self.p = self.char = p
        self.m = 1
        self.poly = None
        self.name = f"GF({p})"
        self.one = 1
        self.minus_one = p - 1

    def __repr__(self) -> str:
        return self.name

    # --- elements ---------------------------------------------------------------
    def add(self, a: int, b: int) -> int:
        return (a + b) % self.p

    def sub(self, a: int, b: int) -> int:
        return (a - b) % self.p

    def neg(self, a: int) -> int:
        return (-a) % self.p

    def mul(self, a: int, b: int) -> int:
        return (a * b) % self.p

    def inv(self, a: int) -> int:
        a %= self.p
        if a == 0:
            raise ZeroDivisionError("inverse of 0")
        return pow(a, self.p - 2, self.p)

    def pow(self, a: int, e: int) -> int:
        return pow(a, e, self.p)

    def frob(self, a: int) -> int:
        """x -> x^p (the identity on GF(p))."""
        return a % self.p

    def pth_root(self, a: int) -> int:
        return a % self.p

    def rand(self, rng: random.Random) -> int:
        return rng.randrange(self.p)

    def elements(self):
        return range(self.p)

    # --- vectors ----------------------------------------------------------------
    def dot(self, x, y) -> int:
        s = 0
        for a, b in zip(x, y):
            s += a * b
        return s % self.p

    def row_sub_scaled(self, dst: List[int], src: List[int], f: int, start: int = 0) -> None:
        """dst[j] -= f * src[j] for j >= start (in place)."""
        p = self.p
        for j in range(start, len(dst)):
            dst[j] = (dst[j] - f * src[j]) % p

    def row_add_scaled(self, dst: List[int], src: List[int], f: int, start: int = 0) -> None:
        """dst[j] += f * src[j] for j >= start (in place)."""
        p = self.p
        for j in range(start, len(dst)):
            dst[j] = (dst[j] + f * src[j]) % p

    def row_scale(self, row: List[int], f: int, start: int = 0) -> None:
        p = self.p
        for j in range(start, len(row)):
            row[j] = (row[j] * f) % p


class BinaryField:
    """GF(2^m) = F_2[x]/(poly). Addition is XOR, multiplication uses a product table."""

    is_binary = True

    def __init__(self, m: int, poly: Optional[int] = None):
        if poly is None:
            poly = DEFAULT_POLYS[m]
        if poly.bit_length() - 1 != m or not _gf2_poly_irreducible(poly):
            raise ValueError(f"0x{poly:X} is not an irreducible polynomial of degree {m}")
        self.m = m
        self.q = 1 << m
        self.p = self.char = 2
        self.poly = poly
        self.name = f"GF(2^{m})" if m > 1 else "GF(2)"
        self.one = 1
        self.minus_one = 1
        q = self.q
        # Product table via exp/log of a generator (found by search: x is not a generator
        # for 0x11B; 0x03 is).
        gen = None
        for g in range(2, q) if q > 2 else [1]:
            x, order = 1, 0
            while True:
                x = clmul_mod(x, g, poly, m)
                order += 1
                if x == 1:
                    break
            if order == q - 1:
                gen = g
                break
        assert gen is not None
        self.gen = gen
        exp = [0] * (2 * q)
        log = [0] * q
        x = 1
        for i in range(q - 1):
            exp[i] = x
            log[x] = i
            x = clmul_mod(x, gen, poly, m)
        for i in range(q - 1, 2 * q):
            exp[i] = exp[i - (q - 1)]
        self.exp, self.log = exp, log
        MUL = [[0] * q for _ in range(q)]
        for a in range(1, q):
            la = log[a]
            row = MUL[a]
            for b in range(1, q):
                row[b] = exp[la + log[b]]
        self.MUL = MUL
        self.INV = [0] + [exp[(q - 1 - log[a]) % (q - 1)] for a in range(1, q)]
        self.SQ = [MUL[a][a] for a in range(q)]
        sqrt = [0] * q
        for a in range(q):
            sqrt[self.SQ[a]] = a
        self.SQRT = sqrt

    def __repr__(self) -> str:
        return self.name + (f"[0x{self.poly:X}]" if self.m > 1 else "")

    # --- elements ---------------------------------------------------------------
    def add(self, a: int, b: int) -> int:
        return a ^ b

    sub = add

    def neg(self, a: int) -> int:
        return a

    def mul(self, a: int, b: int) -> int:
        return self.MUL[a][b]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("inverse of 0")
        return self.INV[a]

    def pow(self, a: int, e: int) -> int:
        if a == 0:
            return 1 if e == 0 else 0
        return self.exp[(self.log[a] * e) % (self.q - 1)]

    def frob(self, a: int) -> int:
        """Frobenius x -> x^2 (an F_2-linear field automorphism)."""
        return self.SQ[a]

    def pth_root(self, a: int) -> int:
        return self.SQRT[a]

    def rand(self, rng: random.Random) -> int:
        return rng.randrange(self.q)

    def elements(self):
        return range(self.q)

    def subfield(self, d: int) -> List[int]:
        """Elements of the subfield GF(2^d) (d | m): the fixed points of x -> x^(2^d)."""
        assert self.m % d == 0
        return [a for a in range(self.q) if self.pow(a, 1 << d) == a]

    def abs_trace(self, a: int) -> int:
        """Absolute trace Tr_{GF(2^m)/GF(2)}(a) in {0, 1}."""
        t, x = 0, a
        for _ in range(self.m):
            t ^= x
            x = self.SQ[x]
        return t

    # --- vectors ----------------------------------------------------------------
    def dot(self, x, y) -> int:
        MUL = self.MUL
        s = 0
        for a, b in zip(x, y):
            s ^= MUL[a][b]
        return s

    def row_sub_scaled(self, dst: List[int], src: List[int], f: int, start: int = 0) -> None:
        mf = self.MUL[f]
        for j in range(start, len(dst)):
            dst[j] ^= mf[src[j]]

    row_add_scaled = row_sub_scaled

    def row_scale(self, row: List[int], f: int, start: int = 0) -> None:
        mf = self.MUL[f]
        for j in range(start, len(row)):
            row[j] = mf[row[j]]


_CACHE: dict = {}


def GF(q: int, poly: Optional[int] = None):
    """GF(q) for prime q or q = 2^m (m <= 8). GF(256) uses 0x11B unless `poly` is given."""
    key = (q, poly)
    if key not in _CACHE:
        if q >= 2 and q & (q - 1) == 0:
            _CACHE[key] = BinaryField(q.bit_length() - 1, poly)
        else:
            _CACHE[key] = PrimeField(q)
    return _CACHE[key]


# =============================================================================
# Matrices (lists of rows)
# =============================================================================

def rand_mat(F, rng: random.Random, m: int, n: int) -> List[List[int]]:
    return [[F.rand(rng) for _ in range(n)] for _ in range(m)]


def identity(n: int) -> List[List[int]]:
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def mat_T(A):
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]


def mat_mul(F, A, B):
    Bt = mat_T(B)
    dot = F.dot
    return [[dot(Ai, Bj) for Bj in Bt] for Ai in A]


def mat_vec(F, A, x):
    dot = F.dot
    return [dot(row, x) for row in A]


def mat_add(F, A, B):
    add = F.add
    return [[add(a, b) for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def mat_sub(F, A, B):
    sub = F.sub
    return [[sub(a, b) for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def mat_neg(F, A):
    neg = F.neg
    return [[neg(a) for a in row] for row in A]


def mat_scale(F, c, A):
    mul = F.mul
    return [[mul(c, a) for a in row] for row in A]


def mat_frob(F, A):
    """Entry-wise Frobenius x -> x^p."""
    fr = F.frob
    return [[fr(a) for a in row] for row in A]


def trace(F, A) -> int:
    t = 0
    for i in range(len(A)):
        t = F.add(t, A[i][i])
    return t


def rank(F, M) -> int:
    """Rank by Gaussian elimination (first nonzero pivot in each column)."""
    A = [row[:] for row in M]
    if not A:
        return 0
    m, n = len(A), len(A[0])
    r = 0
    for c in range(n):
        if r == m:
            break
        piv = next((i for i in range(r, m) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        F.row_scale(A[r], F.inv(A[r][c]), c)
        Ar = A[r]
        for i in range(r + 1, m):
            f = A[i][c]
            if f:
                F.row_sub_scaled(A[i], Ar, f, c)
        r += 1
    return r


def rref_and_nullspace(F, rows, ncols: int) -> Tuple[int, List[int], List[List[int]]]:
    """(rank, pivot columns, basis of the right nullspace) via reduced row echelon form.

    The basis vector for free column fc has a 1 at fc and -RREF[row][fc] at each pivot column,
    exactly as `challenge_breaker.rref_and_nullspace` builds it.
    """
    M = [r[:] for r in rows]
    m = len(M)
    piv_cols: List[int] = []
    r = 0
    for c in range(ncols):
        if r == m:
            break
        piv = next((i for i in range(r, m) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        F.row_scale(M[r], F.inv(M[r][c]), c)
        Mr = M[r]
        for i in range(m):
            if i != r and M[i][c] != 0:
                F.row_sub_scaled(M[i], Mr, M[i][c], c)
        piv_cols.append(c)
        r += 1
    piv_set = set(piv_cols)
    basis: List[List[int]] = []
    for fc in range(ncols):
        if fc in piv_set:
            continue
        vec = [0] * ncols
        vec[fc] = 1
        for row_idx, pc in enumerate(piv_cols):
            vec[pc] = F.neg(M[row_idx][fc])
        basis.append(vec)
    return len(piv_cols), piv_cols, basis


def nullspace(F, rows, ncols: int) -> List[List[int]]:
    return rref_and_nullspace(F, rows, ncols)[2]


def mat_inv(F, A) -> Optional[List[List[int]]]:
    """Inverse by Gauss-Jordan, or None if A is singular."""
    n = len(A)
    M = [A[i][:] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            return None
        M[col], M[piv] = M[piv], M[col]
        F.row_scale(M[col], F.inv(M[col][col]))
        Mc = M[col]
        for r in range(n):
            if r != col and M[r][col] != 0:
                F.row_sub_scaled(M[r], Mc, M[r][col], col)
    return [row[n:] for row in M]


def solve_linear(F, A, b) -> Optional[List[int]]:
    """Unique solution of A x = b, or None if inconsistent or underdetermined."""
    m, k = len(A), len(A[0])
    M = [A[i][:] + [b[i]] for i in range(m)]
    r = 0
    for c in range(k):
        piv = next((i for i in range(r, m) if M[i][c] != 0), None)
        if piv is None:
            return None
        M[r], M[piv] = M[piv], M[r]
        F.row_scale(M[r], F.inv(M[r][c]), c)
        Mr = M[r]
        for i in range(m):
            if i != r and M[i][c] != 0:
                F.row_sub_scaled(M[i], Mr, M[i][c], c)
        r += 1
    for i in range(r, m):
        if M[i][k] != 0:
            return None
    return [M[i][k] for i in range(k)]


def det(F, A) -> int:
    n = len(A)
    if n == 1:
        return A[0][0]
    if n == 2:
        return F.sub(F.mul(A[0][0], A[1][1]), F.mul(A[0][1], A[1][0]))
    M = [row[:] for row in A]
    d = 1
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            return 0
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            d = F.neg(d)
        pv = M[col][col]
        d = F.mul(d, pv)
        ip = F.inv(pv)
        for r in range(col + 1, n):
            if M[r][col] != 0:
                F.row_sub_scaled(M[r], M[col], F.mul(M[r][col], ip), col)
    return d


def rank_np(F, rows) -> int:
    """Rank with numpy (row operations vectorised; product table lookups in GF(2^m))."""
    import numpy as np

    if F.is_binary:
        M = np.array(rows, dtype=np.uint8)
        MUL = np.array(F.MUL, dtype=np.uint8)
        INV = np.array(F.INV, dtype=np.uint8)
    else:
        M = np.array(rows, dtype=np.int64) % F.p
    m, n = M.shape
    r = 0
    for c in range(n):
        if r == m:
            break
        nz = np.flatnonzero(M[r:, c])
        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            M[[r, p]] = M[[p, r]]
        if F.is_binary:
            M[r, c:] = MUL[INV[M[r, c]], M[r, c:]]
        else:
            M[r, c:] = (M[r, c:] * F.inv(int(M[r, c]))) % F.p
        below = r + 1 + np.flatnonzero(M[r + 1:, c])
        if below.size:
            f = M[below, c]
            if F.is_binary:
                M[below, c:] ^= MUL[f[:, None], M[r, c:][None, :]]
            else:
                M[below, c:] = (M[below, c:] - f[:, None] * M[r, c:][None, :]) % F.p
        r += 1
    return r


def gf2_rank_bits(rows_bits: List[int]) -> int:
    """Rank over GF(2) of rows given as Python int bit masks."""
    basis: dict = {}
    r = 0
    for v in rows_bits:
        while v:
            h = v.bit_length() - 1
            if h in basis:
                v ^= basis[h]
            else:
                basis[h] = v
                r += 1
                break
    return r


# =============================================================================
# Univariate polynomials (coefficient lists, constant term first)
# =============================================================================

def poly_trim(F, p: List[int]) -> List[int]:
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p if p else [0]


def poly_is_zero(p: List[int]) -> bool:
    return len(p) == 1 and p[0] == 0


def poly_add(F, a, b):
    n = max(len(a), len(b))
    a = list(a) + [0] * (n - len(a))
    b = list(b) + [0] * (n - len(b))
    return poly_trim(F, [F.add(x, y) for x, y in zip(a, b)])


def poly_sub(F, a, b):
    n = max(len(a), len(b))
    a = list(a) + [0] * (n - len(a))
    b = list(b) + [0] * (n - len(b))
    return poly_trim(F, [F.sub(x, y) for x, y in zip(a, b)])


def poly_mul(F, a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] = F.add(out[i + j], F.mul(x, y))
    return poly_trim(F, out)


def poly_divmod(F, a, b):
    a = poly_trim(F, a)
    b = poly_trim(F, b)
    da, db = len(a) - 1, len(b) - 1
    if da < db or (da == 0 and a[0] == 0):
        return [0], a
    inv_lb = F.inv(b[-1])
    quo = [0] * (da - db + 1)
    rem = a[:]
    for i in range(da - db, -1, -1):
        coeff = F.mul(rem[i + db], inv_lb)
        quo[i] = coeff
        if coeff:
            for j in range(db + 1):
                rem[i + j] = F.sub(rem[i + j], F.mul(coeff, b[j]))
    return poly_trim(F, quo), poly_trim(F, rem)


def poly_monic(F, a):
    a = poly_trim(F, a)
    il = F.inv(a[-1])
    return [F.mul(x, il) for x in a]


def poly_gcd(F, a, b):
    """Monic gcd."""
    a, b = poly_trim(F, a), poly_trim(F, b)
    while not poly_is_zero(b):
        _, r = poly_divmod(F, a, b)
        a, b = b, r
    return poly_monic(F, a)


def poly_powmod(F, base, exp: int, mod):
    res = [1]
    b = poly_divmod(F, base, mod)[1]
    e = exp
    while e > 0:
        if e & 1:
            res = poly_divmod(F, poly_mul(F, res, b), mod)[1]
        b = poly_divmod(F, poly_mul(F, b, b), mod)[1]
        e >>= 1
    return res


def poly_deriv(F, a):
    if len(a) <= 1:
        return [0]
    out = []
    for i in range(1, len(a)):
        c = 0
        for _ in range(i % F.p):  # i * a_i with i taken mod the characteristic
            c = F.add(c, a[i])
        out.append(c)
    return poly_trim(F, out)


def poly_eval(F, f, x: int) -> int:
    v = 0
    for c in reversed(f):
        v = F.add(F.mul(v, x), c)
    return v


def poly_x_qd_minus_x(F, f, x_pow):
    """(x_pow - x) as a trimmed polynomial, x_pow = x^(q^d) mod f."""
    diff = list(x_pow) + [0] * max(0, 2 - len(x_pow))
    diff[1] = F.sub(diff[1], 1)
    return poly_trim(F, diff)


def poly_sqfree_decomposition(F, f) -> List[Tuple[List[int], int]]:
    """Square-free decomposition of a monic f: [(g, e)] with g square-free and f = prod g^e.

    Characteristic-p version (handles f' = 0 by taking p-th roots of the coefficients).
    """
    f = poly_monic(F, f)
    if len(f) == 1:
        return []
    out: List[Tuple[List[int], int]] = []
    c = poly_gcd(F, f, poly_deriv(F, f))
    w = poly_divmod(F, f, c)[0]
    i = 1
    while len(w) > 1:
        y = poly_gcd(F, w, c)
        fac = poly_divmod(F, w, y)[0]
        if len(fac) > 1:
            out.append((poly_monic(F, fac), i))
        w = y
        c = poly_divmod(F, c, y)[0]
        i += 1
    if len(c) > 1:
        p = F.p
        root = [F.pth_root(c[k]) for k in range(0, len(c), p)]
        for g, e in poly_sqfree_decomposition(F, root):
            out.append((g, e * p))
    return out


def _edf_split_char2(F, h, d: int, rng: random.Random):
    """One splitting attempt for equal-degree factorisation in characteristic 2.

    For a random a, Tr(a) = a + a^2 + ... + a^(2^(m d - 1)) mod h takes values in GF(2) on
    each degree-d factor, so gcd(Tr(a), h) is a proper factor with probability about 1/2.
    """
    deg_h = len(h) - 1
    a = poly_trim(F, [F.rand(rng) for _ in range(deg_h)])
    if len(a) <= 1:
        return None
    g1 = poly_gcd(F, a, h)
    if 1 < len(g1) < len(h):
        return g1
    t = a
    acc = a
    for _ in range(F.m * d - 1):
        t = poly_divmod(F, poly_mul(F, t, t), h)[1]
        acc = poly_add(F, acc, t)
    g2 = poly_gcd(F, acc, h)
    if 1 < len(g2) < len(h):
        return g2
    return None


def poly_factor_monic_sqfree(F, f, rng: random.Random) -> List[List[int]]:
    """Distinct-degree + equal-degree factorisation of a square-free monic f.

    Odd q: the Cantor-Zassenhaus loop of `challenge_breaker.poly_factor_monic_sqfree`, with
    the same random draws, so the factors come out in the same order. q = 2^m: the
    equal-degree split uses the trace map instead of a^((q^d - 1)/2).
    """
    q = F.q
    factors: List[List[int]] = []
    f = poly_trim(F, f)
    d = 1
    x_pow = [0, 1]
    while len(f) - 1 >= 2 * d:
        x_pow = poly_powmod(F, x_pow, q, f)
        g = poly_gcd(F, f, poly_x_qd_minus_x(F, f, x_pow))
        if len(g) > 1:
            stack = [g]
            exp = (q ** d - 1) // 2
            while stack:
                h = stack.pop()
                if len(h) - 1 == d:
                    factors.append(h)
                    continue
                deg_h = len(h) - 1
                if F.is_binary:
                    while True:
                        s = _edf_split_char2(F, h, d, rng)
                        if s is not None:
                            stack.append(s)
                            stack.append(poly_divmod(F, h, s)[0])
                            break
                    continue
                while True:
                    a = poly_trim(F, [F.rand(rng) for _ in range(deg_h)])
                    if len(a) <= 1:
                        continue
                    g1 = poly_gcd(F, a, h)
                    if 1 < len(g1) < len(h):
                        stack.append(g1)
                        stack.append(poly_divmod(F, h, g1)[0])
                        break
                    ap = poly_powmod(F, a, exp, h)
                    ap[0] = F.sub(ap[0], 1)
                    g2 = poly_gcd(F, poly_trim(F, ap), h)
                    if 1 < len(g2) < len(h):
                        stack.append(g2)
                        stack.append(poly_divmod(F, h, g2)[0])
                        break
            f = poly_divmod(F, f, g)[0]
            x_pow = poly_divmod(F, x_pow, f)[1]
        d += 1
    if len(f) > 1:
        factors.append(poly_monic(F, f))
    return factors


def poly_factor(F, f, rng: random.Random) -> List[Tuple[List[int], int]]:
    """Full factorisation of a monic f into (irreducible monic factor, multiplicity).

    A square-free f goes straight to `poly_factor_monic_sqfree` (same random draws and
    order as the original odd-q code).
    """
    out: List[Tuple[List[int], int]] = []
    for g, e in poly_sqfree_decomposition(F, f):
        for h in poly_factor_monic_sqfree(F, g, rng):
            out.append((h, e))
    return out


def is_irred_and_root_count(F, f) -> Tuple[bool, int]:
    """Rabin irreducibility test and number of distinct roots in the field.

    Same logic as `novel_attacks_1_to_4.is_irred_and_root_count`, for any field.
    """
    deg = len(f) - 1
    roots = sum(1 for lam in F.elements() if poly_eval(F, f, lam) == 0)
    if roots > 0 and deg > 1:
        return False, roots
    x_pow = [0, 1]
    for d in range(1, deg // 2 + 1):
        x_pow = poly_powmod(F, x_pow, F.q, f)
        g = poly_gcd(F, f, poly_x_qd_minus_x(F, f, x_pow))
        if len(g) > 1:
            return False, roots
    return True, roots


def charpoly_via_krylov(F, W, rng: random.Random) -> List[int]:
    """Characteristic polynomial of a cyclic matrix W from one Krylov sequence (monic).

    Same random draws as `challenge_breaker.charpoly_via_krylov`; raises RuntimeError if W
    looks non-cyclic after 20 starting vectors.
    """
    n = len(W)
    for _ in range(20):
        v = [F.rand(rng) for _ in range(n)]
        vecs = [v]
        cur = v
        for _ in range(n):
            cur = mat_vec(F, W, cur)
            vecs.append(cur)
        A = [[vecs[j][i] for j in range(n)] for i in range(n)]
        rhs = [F.neg(vecs[n][i]) for i in range(n)]
        sol = solve_linear(F, A, rhs)
        if sol is not None:
            return sol + [1]
    raise RuntimeError("Matrix was non-cyclic over 20 trials")


def eval_poly_mat(F, poly, W):
    """p(W) by Horner's rule."""
    n = len(W)
    res = [[0] * n for _ in range(n)]
    for coeff in reversed(poly):
        res = mat_mul(F, res, W)
        for i in range(n):
            res[i][i] = F.add(res[i][i], coeff)
    return res


# =============================================================================
# Self-test
# =============================================================================

def _selftest() -> None:
    rng = random.Random(1)
    F256 = GF(256)
    # FIPS-197 Section 4.2: {57} . {83} = {c1}, {57} . {13} = {fe}.
    assert F256.mul(0x57, 0x83) == 0xC1 and F256.mul(0x57, 0x13) == 0xFE
    assert all(F256.mul(a, b) == clmul_mod(a, b, 0x11B, 8) for a in range(256) for b in range(0, 256, 7))
    for q in (2, 4, 16, 256, 7, 251):
        F = GF(q)
        for _ in range(2000):
            a, b, c = F.rand(rng), F.rand(rng), F.rand(rng)
            assert F.mul(F.mul(a, b), c) == F.mul(a, F.mul(b, c))
            assert F.mul(a, F.add(b, c)) == F.add(F.mul(a, b), F.mul(a, c))
            assert F.add(F.sub(a, b), b) == a
            if a:
                assert F.mul(a, F.inv(a)) == 1
            assert F.frob(F.add(a, b)) == F.add(F.frob(a), F.frob(b))
            assert F.pth_root(F.pow(a, F.p)) == a
        # Linear algebra: A * A^-1 = I, rank of a product of rank-r factors, det multiplicative.
        for n in (3, 6):
            A = rand_mat(F, rng, n, n)
            Ai = mat_inv(F, A)
            if Ai is not None:
                assert mat_mul(F, A, Ai) == identity(n)
                assert det(F, A) != 0
            B = rand_mat(F, rng, n, n)
            assert det(F, mat_mul(F, A, B)) == F.mul(det(F, A), det(F, B))
            U, V = rand_mat(F, rng, n, 2), rand_mat(F, rng, 2, n)
            r = rank(F, mat_mul(F, U, V))
            assert r <= 2 and r == rank_np(F, mat_mul(F, U, V))
            rk, _, ns = rref_and_nullspace(F, A, n)
            assert rk + len(ns) == n and all(not any(mat_vec(F, A, v)) for v in ns)
        # Factorisation: product of random monic polynomials, with a repeated factor.
        for _ in range(5):
            g1 = [F.rand(rng) for _ in range(3)] + [1]
            g2 = [F.rand(rng) for _ in range(2)] + [1]
            f = poly_mul(F, poly_mul(F, g1, g2), g2)
            fac = poly_factor(F, f, rng)
            prod = [1]
            for h, e in fac:
                ok, _ = is_irred_and_root_count(F, h)
                assert ok or len(h) == 2, (q, h)
                for _ in range(e):
                    prod = poly_mul(F, prod, h)
            assert prod == f, (q, f, fac)
        # Characteristic polynomial: chi(W) = 0.
        W = rand_mat(F, rng, 5, 5)
        try:
            chi = charpoly_via_krylov(F, W, rng)
            assert not any(any(r) for r in eval_poly_mat(F, chi, W))
        except RuntimeError:
            pass
    assert sorted(F256.subfield(4)) == sorted(set(F256.subfield(4)))
    assert len(F256.subfield(4)) == 16 and len(F256.subfield(2)) == 4 and F256.subfield(1) == [0, 1]
    print("fields.py self-test passed: GF(2), GF(4), GF(16), GF(256)[0x11B], GF(7), GF(251)")


if __name__ == "__main__":
    _selftest()
