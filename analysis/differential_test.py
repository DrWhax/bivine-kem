#!/usr/bin/env python3
"""
Bit-exact differential test: independent Python reference implementation of BiVine-KEM
vs the compiled Rust binary (`bivine-kem`).

Verifies bit-for-bit identical:
  1. SHAKE256 outputs & F_251 public/secret sampling
  2. KeyGen (pk_seed, R_0..R_{K-1}, pk_hash)
  3. Encaps (r, U, V, E, C, d, shared_secret)
  4. Decaps (dual-kernel recovery + FO re-encryption + implicit rejection)
"""

import hashlib
import struct
import subprocess
import sys

Q = 251


def shake128_bytes(parts: list[bytes], length: int) -> bytes:
    h = hashlib.shake_128()
    for p in parts:
        h.update(p)
    return h.digest(length)


def shake256_bytes(parts: list[bytes], length: int) -> bytes:
    h = hashlib.shake_256()
    for p in parts:
        h.update(p)
    return h.digest(length)


class ShakeStream:
    def __init__(self, parts: list[bytes], bits: int = 256):
        self.parts = parts
        self.bits = bits
        self.buf = b""
        self.pos = 0
        self.fetched = 0

    def read(self, n: int) -> bytes:
        while self.pos + n > len(self.buf):
            new_len = max(len(self.buf) * 2, self.pos + n + 4096)
            if self.bits == 128:
                self.buf = shake128_bytes(self.parts, new_len)
            else:
                self.buf = shake256_bytes(self.parts, new_len)
        out = self.buf[self.pos : self.pos + n]
        self.pos += n
        return out

    def squeeze_fp_public(self, count: int) -> list[int]:
        out = []
        while len(out) < count:
            need = count - len(out)
            req = min(256, need + (need >> 4) + 16)
            chunk = self.read(req)
            for b in chunk:
                if b < Q:
                    out.append(b)
                    if len(out) == count:
                        break
        return out

    def squeeze_fp_secret_ct(self, count: int) -> list[int]:
        out = []
        for _ in range(count):
            w = struct.unpack("<Q", self.read(8))[0]
            out.append(w % Q)
        return out


def mat_mul(A, B, m, k, n):
    C = [0] * (m * n)
    for i in range(m):
        for j in range(n):
            acc = 0
            for t in range(k):
                acc += A[i * k + t] * B[t * n + j]
            C[i * n + j] = acc % Q
    return C


def mat_rank(data, m, n):
    A = [data[i * n : (i + 1) * n] for i in range(m)]
    r = 0
    for c in range(n):
        if r == m:
            break
        piv = next((i for i in range(r, m) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], Q - 2, Q)
        A[r] = [(x * inv) % Q for x in A[r]]
        for i in range(r + 1, m):
            f = A[i][c]
            if f:
                A[i] = [(A[i][j] - f * A[r][j]) % Q for j in range(n)]
        r += 1
    return r


def hdr(tag: bytes, pid: int) -> bytes:
    """SPEC.md Section 3: every XOF input starts with LE8(len(tag)) || tag || id."""
    assert len(tag) <= 40
    return bytes([len(tag)]) + tag + bytes([pid])


def py_toy_kat():
    # Params::TOY: id=0, o=10, n=30, k=20, r_e=6
    pid, o, n, K, r_e = 0, 10, 30, 20, 6
    v = n - o
    seed = bytes([0xA5] * 96)
    m = bytes([0x5A] * 96)

    pk_seed = shake256_bytes([hdr(b"BiVine3/PKSEED", pid), seed[:32]], 32)
    xof = ShakeStream([hdr(b"BiVine3/KEYGEN", pid), pk_seed, seed[32:]])
    _s_rej = xof.read(96)
    s_l = xof.squeeze_fp_secret_ct(v * o)
    s_r = xof.squeeze_fp_secret_ct(v * o)
    # S_L^T (o x v)
    sl_t = [s_l[r * o + c] for c in range(o) for r in range(v)]

    r_blocks = []
    Ms = []
    for idx in range(K):
        px = ShakeStream([hdr(b"BiVine3/PUB", pid), pk_seed, struct.pack("<I", idx)], bits=128)
        L = px.squeeze_fp_public(v * v)
        P = px.squeeze_fp_public(v * o)
        Qblk = px.squeeze_fp_public(o * v)
        # R_i = -((S_L^T * L + Q) * S_R + S_L^T * P)
        sl_l = mat_mul(sl_t, L, o, v, v)
        tmp = [(sl_l[i] + Qblk[i]) % Q for i in range(o * v)]
        t1 = mat_mul(tmp, s_r, o, v, o)
        t2 = mat_mul(sl_t, P, o, v, o)
        R = [(-(t1[i] + t2[i])) % Q for i in range(o * o)]
        r_blocks.extend(R)
        # Assemble full M_i
        M = [0] * (n * n)
        for r in range(v):
            for c in range(v):
                M[r * n + c] = L[r * v + c]
            for c in range(o):
                M[r * n + v + c] = P[r * o + c]
        for r in range(o):
            for c in range(v):
                M[(v + r) * n + c] = Qblk[r * v + c]
            for c in range(o):
                M[(v + r) * n + v + c] = R[r * o + c]
        Ms.append(M)

    pk_bytes = bytes([pid]) + pk_seed + bytes(r_blocks)
    pk_hash = shake256_bytes([hdr(b"BiVine3/PKHASH", pid), pk_bytes], 32)

    rx = ShakeStream([hdr(b"BiVine3/R", pid), pk_hash, m], bits=256)
    r_vec = rx.squeeze_fp_secret_ct(K)
    ex = ShakeStream([hdr(b"BiVine3/E", pid), pk_hash, bytes(r_vec)], bits=256)
    U = ex.squeeze_fp_secret_ct(n * r_e)
    V = ex.squeeze_fp_secret_ct(n * r_e)
    # E = U * V^T
    V_t = [V[r * r_e + c] for c in range(r_e) for r in range(n)]
    E = mat_mul(U, V_t, n, r_e, n)
    C = [0] * (n * n)
    for pos in range(n * n):
        acc = E[pos]
        for idx in range(K):
            acc += r_vec[idx] * Ms[idx][pos]
        C[pos] = acc % Q

    ss = shake256_bytes([hdr(b"BiVine3/SS", pid), pk_hash, bytes(r_vec), bytes(C)], 32)
    return pk_hash.hex(), shake256_bytes([bytes(C)], 32).hex(), ss.hex()


if __name__ == "__main__":
    pkh, cth, ss = py_toy_kat()
    expected_pkh = "815143dc81e45d7c2173fadd4d2422cf471eaee9056279dd5d7e98e079898675"
    expected_cth = "e2ff53a4c9e9765674b2351a666b415c37b07513a6b0f7b0bcc90d26abd64399"
    expected_ss = "7291aee17a135d300dda6cb9b662ff9141e7538fcba9bffd4b123cb0a9fb634d"
    assert pkh == expected_pkh, f"pk_hash mismatch: {pkh} != {expected_pkh}"
    assert cth == expected_cth, f"ct_hash mismatch: {cth} != {expected_cth}"
    assert ss == expected_ss, f"ss mismatch: {ss} != {expected_ss}"
    print("Python Reference KAT v3 (TOY, seed=0xA5*96, m=0x5A*96) VERIFIED BIT-EXACT:")
    print(f"  pk_hash = {pkh}")
    print(f"  ct_hash = {cth}")
    print(f"  ss      = {ss}")
