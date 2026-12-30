#!/usr/bin/env python3
"""
Bit-exact differential test: an independent Python reference implementation of BiVine-KEM
(GF(2^8), AES polynomial x^8 + x^4 + x^3 + x + 1) checked against the vectors of SPEC.md,
Section 7, which the Rust implementation produces.

The reference shares no code with the Rust crate: the field product is the textbook
shift-and-add multiply with reduction (not the carry-less/table kernels of the crate), and
decapsulation follows SPEC.md Section 6.4 with plain Gaussian elimination.

Verifies bit-for-bit identical:
  1. SHAKE outputs and field sampling (one byte per element)
  2. KeyGen (pk_seed, R_0..R_{K-1}, pk_hash)
  3. Encaps (r, U, V, E = U V^T, C, shared secret)
  4. Decaps of the valid ciphertext (both kernel branches, solve, FO re-encryption) and implicit
     rejection of a modified ciphertext
"""

import hashlib
import struct

POLY = 0x11B


def gf_mul(a: int, b: int) -> int:
    """Shift-and-add multiplication in GF(2^8) mod 0x11B (reference, variable time)."""
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x100:
            a ^= POLY
    return r


def gf_inv(a: int) -> int:
    """Inverse by search (0 has none; callers never invert 0)."""
    assert a != 0
    for x in range(1, 256):
        if gf_mul(a, x) == 1:
            return x
    raise AssertionError


def shake_bytes(parts: list[bytes], length: int, bits: int) -> bytes:
    h = hashlib.shake_128() if bits == 128 else hashlib.shake_256()
    for p in parts:
        h.update(p)
    return h.digest(length)


class ShakeStream:
    def __init__(self, parts: list[bytes], bits: int = 256):
        self.parts = parts
        self.bits = bits
        self.buf = b""
        self.pos = 0

    def read(self, n: int) -> bytes:
        while self.pos + n > len(self.buf):
            self.buf = shake_bytes(self.parts, max(2 * len(self.buf), self.pos + n + 4096), self.bits)
        out = self.buf[self.pos : self.pos + n]
        self.pos += n
        return out

    def squeeze_fp(self, count: int) -> list[int]:
        """SPEC.md Section 4: every squeezed byte is one field element."""
        return list(self.read(count))


def mat_mul(A, B, m, k, n):
    C = [0] * (m * n)
    for i in range(m):
        for t in range(k):
            a = A[i * k + t]
            if a:
                for j in range(n):
                    C[i * n + j] ^= gf_mul(a, B[t * n + j])
    return C


def transpose(A, m, n):
    return [A[r * n + c] for c in range(n) for r in range(m)]


def rref(rows, ncols):
    """Reduced row echelon form in place; returns the pivot columns."""
    piv_cols = []
    r = 0
    for c in range(ncols):
        p = next((i for i in range(r, len(rows)) if rows[i][c]), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        inv = gf_inv(rows[r][c])
        rows[r] = [gf_mul(x, inv) for x in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c]:
                f = rows[i][c]
                rows[i] = [x ^ gf_mul(f, y) for x, y in zip(rows[i], rows[r])]
        piv_cols.append(c)
        r += 1
        if r == len(rows):
            break
    return piv_cols


def nullspace(A, m, n, t):
    """The first `t` vectors of the RREF basis of {x : A x = 0} (zero-padded), and nullity > 0."""
    rows = [A[i * n : (i + 1) * n] for i in range(m)]
    pc = rref(rows, n)
    basis = []
    for fc in [c for c in range(n) if c not in pc]:
        v = [0] * n
        v[fc] = 1
        for ri, c in enumerate(pc):
            v[c] = rows[ri][fc]  # characteristic 2: -a = a
        basis.append(v)
    has = len(basis) > 0
    basis = (basis + [[0] * n] * t)[:t]
    return basis, has


def solve_unique(A, b, m, k):
    """x with A x = b if A (m x k) has full column rank and the system is consistent, else None."""
    rows = [A[i * k : (i + 1) * k] + [b[i]] for i in range(m)]
    pc = rref(rows, k)
    if pc != list(range(k)):
        return None
    if any(rows[i][k] for i in range(k, m)):
        return None
    return [rows[i][k] for i in range(k)]


def hdr(tag: bytes, pid: int) -> bytes:
    """SPEC.md Section 3: every XOF input starts with LE8(len(tag)) || tag || id."""
    assert len(tag) <= 40
    return bytes([len(tag)]) + tag + bytes([pid])


def keygen(pid, o, n, K, seed):
    v = n - o
    pk_seed = shake_bytes([hdr(b"BiVine3/PKSEED", pid), seed[:32]], 32, 256)
    xof = ShakeStream([hdr(b"BiVine3/KEYGEN", pid), pk_seed, seed[32:]])
    s_rej = xof.read(96)
    s_l = xof.squeeze_fp(v * o)
    s_r = xof.squeeze_fp(v * o)
    sl_t = transpose(s_l, v, o)
    r_blocks, Ms = [], []
    for idx in range(K):
        px = ShakeStream([hdr(b"BiVine3/PUB", pid), pk_seed, struct.pack("<I", idx)], bits=128)
        L = px.squeeze_fp(v * v)
        P = px.squeeze_fp(v * o)
        Qb = px.squeeze_fp(o * v)
        # R_i = (S_L^T L + Q) S_R + S_L^T P (characteristic 2: no sign)
        tmp = [x ^ y for x, y in zip(mat_mul(sl_t, L, o, v, v), Qb)]
        R = [x ^ y for x, y in zip(mat_mul(tmp, s_r, o, v, o), mat_mul(sl_t, P, o, v, o))]
        r_blocks.extend(R)
        M = [0] * (n * n)
        for r in range(v):
            M[r * n : r * n + v] = L[r * v : (r + 1) * v]
            M[r * n + v : (r + 1) * n] = P[r * o : (r + 1) * o]
        for r in range(o):
            M[(v + r) * n : (v + r) * n + v] = Qb[r * v : (r + 1) * v]
            M[(v + r) * n + v : (v + r + 1) * n] = R[r * o : (r + 1) * o]
        Ms.append(M)
    pk_bytes = bytes([pid]) + pk_seed + bytes(r_blocks)
    pk_hash = shake_bytes([hdr(b"BiVine3/PKHASH", pid), pk_bytes], 32, 256)
    return pk_hash, Ms, (s_l, s_r, s_rej)


def derive_e(pid, n, r_e, pk_hash, r_vec):
    ex = ShakeStream([hdr(b"BiVine3/E", pid), pk_hash, bytes(r_vec)])
    U = ex.squeeze_fp(n * r_e)
    V = ex.squeeze_fp(n * r_e)
    return mat_mul(U, transpose(V, n, r_e), n, r_e, n)


def combine(Ms, coeffs, n):
    C = [0] * (n * n)
    for c, M in zip(coeffs, Ms):
        if c:
            for pos in range(n * n):
                C[pos] ^= gf_mul(c, M[pos])
    return C


def encaps(pid, n, K, r_e, pk_hash, Ms, m):
    rx = ShakeStream([hdr(b"BiVine3/R", pid), pk_hash, m])
    r_vec = rx.squeeze_fp(K)
    E = derive_e(pid, n, r_e, pk_hash, r_vec)
    C = [x ^ y for x, y in zip(combine(Ms, r_vec, n), E)]
    ss = shake_bytes([hdr(b"BiVine3/SS", pid), pk_hash, bytes(r_vec), bytes(C)], 32, 256)
    return bytes(C), ss


def decaps(pid, o, n, K, r_e, pk_hash, Ms, sk, C):
    """SPEC.md Section 6.4 (single path, no fault redundancy)."""
    s_l, s_r, s_rej = sk
    v = n - o
    t = 3
    Cm = list(C)
    # Y = (S_L^T C_top + C_bot) [S_R; I]
    T = [x ^ y for x, y in zip(mat_mul(transpose(s_l, v, o), Cm[: v * n], o, v, n), Cm[v * n :])]
    Y = [0] * (o * o)
    for i in range(o):
        left = T[i * n : i * n + v]
        row = mat_mul(left, s_r, 1, v, o)
        Y[i * o : (i + 1) * o] = [a ^ b for a, b in zip(row, T[i * n + v : (i + 1) * n])]
    ws, has_r = nullspace(Y, o, o, t)
    zs, has_l = nullspace(transpose(Y, o, o), o, o, t)
    xs = [mat_mul(s_r, w, v, o, 1) + w for w in ws]
    ys = [mat_mul(s_l, z, v, o, 1) + z for z in zs]
    # Right system: sum_i r_i (M_i x_j) = C x_j; left: sum_i r_i (y_j^T M_i) = y_j^T C
    def right(M, x):
        return mat_mul(M, x, n, n, 1)

    def left(M, y):
        return mat_mul(y, M, 1, n, n)

    cands = []
    for has, vecs, f in ((has_r, xs, right), (has_l, ys, left)):
        A = [0] * (t * n * K)
        b = []
        for j, vec in enumerate(vecs):
            for i, M in enumerate(Ms):
                col = f(M, vec)
                for row in range(n):
                    A[(j * n + row) * K + i] = col[row]
            b += f(Cm, vec)
        r_hat = solve_unique(A, b, t * n, K)
        ok = False
        if has and r_hat is not None:
            E = derive_e(pid, n, r_e, pk_hash, r_hat)
            ok = [x ^ y for x, y in zip(combine(Ms, r_hat, n), E)] == Cm
        cands.append((ok, r_hat))
    for ok, r_hat in cands:
        if ok:
            return shake_bytes([hdr(b"BiVine3/SS", pid), pk_hash, bytes(r_hat), C], 32, 256)
    return shake_bytes([hdr(b"BiVine3/REJ", pid), pk_hash, s_rej, C], 32, 256)


def py_toy_kat():
    # Params::TOY: id=0, o=10, n=30, K=20, r_e=6
    pid, o, n, K, r_e = 0, 10, 30, 20, 6
    seed = bytes([0xA5] * 96)
    m = bytes([0x5A] * 96)
    pk_hash, Ms, sk = keygen(pid, o, n, K, seed)
    C, ss = encaps(pid, n, K, r_e, pk_hash, Ms, m)
    ss_dec = decaps(pid, o, n, K, r_e, pk_hash, Ms, sk, C)
    assert ss_dec == ss, "reference decapsulation of the valid ciphertext failed"
    bad = bytearray(C)
    bad[0] ^= 1
    ss_rej = decaps(pid, o, n, K, r_e, pk_hash, Ms, sk, bytes(bad))
    assert ss_rej != ss, "a modified ciphertext must be rejected"
    return pk_hash.hex(), shake_bytes([C], 32, 256).hex(), ss.hex(), ss_rej.hex()


if __name__ == "__main__":
    # Self-check of the reference field: the AES example {57} * {83} = {c1}, and x * x^-1 = 1.
    assert gf_mul(0x57, 0x83) == 0xC1
    assert all(gf_mul(a, gf_inv(a)) == 1 for a in range(1, 256))
    pkh, cth, ss, ss_rej = py_toy_kat()
    expected_pkh = "7621d5371f56f5d2b6d7478d901113e7e06f5cf78d63f3a86fbff346f1dc19dc"
    expected_cth = "6910bc3ecb48591fabd853021c8f364a396a95bf3fbb397f0f6d86e193328359"
    expected_ss = "51589264c7a585b3e96a584832f3627babd5aef5170ba0d096b493d6cbe03fb2"
    expected_rej = "208887b89f08affa70ccbe1581b2a0f712f557025a4d94d26a3ce7d6a4cc9c7f"
    assert pkh == expected_pkh, f"pk_hash mismatch: {pkh} != {expected_pkh}"
    assert cth == expected_cth, f"ct_hash mismatch: {cth} != {expected_cth}"
    assert ss == expected_ss, f"ss mismatch: {ss} != {expected_ss}"
    assert ss_rej == expected_rej, f"rejection key mismatch: {ss_rej} != {expected_rej}"
    print("Python reference KAT v3 (TOY, seed=0xA5*96, m=0x5A*96) VERIFIED BIT-EXACT:")
    print(f"  pk_hash = {pkh}")
    print(f"  ct_hash = {cth}")
    print(f"  ss      = {ss}")
    print(f"  ss_rej  = {ss_rej} (C[0] ^= 1)")
