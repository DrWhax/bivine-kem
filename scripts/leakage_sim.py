#!/usr/bin/env python3
"""Cortex-M3 transition-leakage simulator for the masked gadgets (Unicorn emulation).

The masking proofs and the source-level leakage tests in `masked.rs` count *values*. A Cortex-M3
also leaks *transitions*: the Hamming distance between the old and new contents of a register, of
the ALU operand buses and of the memory bus. If register allocation puts share 1 of a value into
the register that held share 0, one leakage sample depends on two shares, and a second-order
attack needs only one more sample (the third share). Source code cannot see this, so this script
measures the compiled code.

It builds `bench/leakage_sim/harness` (the gadgets of `masked.rs` as the decapsulation inlines
them, for `thumbv7m-none-eabi`), loads the ELF into Unicorn and runs every gadget on many traces
in two classes that differ only in the secret (fixed-versus-fixed): the shares and the mask
randomness are fresh in every trace. Samples follow the cycles of the core:

  - every instruction gives one sample: HD between its first and second source operands and those
    of the previous instruction with operands (the ALU input buses keep their last value), plus
    HD(old, new) + HW(new) of the first register it writes;
  - every further register it writes (`ldrd`, `ldm`, `pop`) gives its own sample, as the M3
    writes one register per cycle;
  - every memory access gives its own sample: HD between the bus word and the previous bus word
    (a load drives the whole aligned 32-bit word, as SRAM returns it), plus HD(old cell, new
    cell) for a store.

Memory accesses are decoded from the instruction (Capstone operands, register values, the
condition of an IT block), not taken from Unicorn memory hooks: with a memory hook attached,
Unicorn 2.1 mistranslates IT blocks that contain a conditional load or store. Two checks keep the
decoder and the emulator honest. The first trace of every chunk checks each decoded access against
what the instruction did (the loaded register holds the decoded word, the stored cell the decoded
value), and every trace is replayed on a second emulator without hooks, whose outputs must match.

Samples that are the same in every trace (public data only) are dropped. Then, per gadget:

  1  first order: Welch t-test per sample;
  2u second order, univariate: t-test on the squared centred samples;
  2b second order, bivariate: t-test on the product of every pair of centred samples (all pairs).

Each threshold is the two-sided normal quantile for a family-wise false-alarm rate of 1e-3 over
that test's number of statistics (Bonferroni). Every gadget runs with 3 shares (`name/3`) and
with 5 shares (`name/5`). The run passes when

  - no gadget leaks at first order;
  - no 5-share gadget leaks at second order (univariate or bivariate);
  - both positive controls (`ctl_*`, deliberately leaky code in the harness) are caught, so a
    broken simulator cannot look like a pass.

Second-order leaks of 3-share gadgets are reported but expected: with transitions, one sample can
depend on two of the three shares, which no 3-share code can rule out. That is why
`MaskedSecretKey5` exists.

`zero_check` is long (43k and 130k cycles); the all-pairs test runs on at most 2^12 traces per
class for it, and `--quick` skips it.

Usage:
  python3 scripts/leakage_sim.py                 # every gadget, 2^14 traces per class
  python3 scripts/leakage_sim.py --only mul_fp/5 --traces 65536
  python3 scripts/leakage_sim.py --list
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import Pool

import numpy as np

try:
    import capstone
    from unicorn import UC_ARCH_ARM, UC_HOOK_CODE, \
        UC_MODE_MCLASS, UC_MODE_THUMB, Uc
    from unicorn import arm_const as A
except ImportError as e:  # pragma: no cover
    sys.exit(f"leakage_sim.py needs unicorn and capstone (pip install unicorn==2.1.4 \"capstone<6\"): {e}")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARNESS = os.path.join(REPO, "bench", "leakage_sim", "harness")
TARGET = "thumbv7m-none-eabi"
FLASH, RAM, SIZE = 0x0000_0000, 0x2000_0000, 4 << 20
STACK_TOP = RAM + SIZE - 64
SENTINEL = 0x3000_0000  # return address: the emulation stops when PC reaches it
IN_BYTES = 3 * 1280     # BVH_IN / BVH_OUT: 3 inputs x 5 shares x 256 bytes

# =============================================================================
# Gadgets: id (position in GADGETS of harness/src/main.rs), inputs, classes
# =============================================================================


@dataclass
class Var:
    """A shared input: `n` elements of `w` bytes; `kind` picks the two secret classes."""
    n: int
    w: int = 1
    kind: str = "any"  # any | bit | mask | zero


@dataclass
class Gadget:
    name: str
    hid: int
    vars: list
    control: bool = False   # positive control: must fail
    note: str = ""
    d: int = 3              # number of shares
    max_traces: int = 0     # cap on traces per class (memory of the all-pairs test), 0 = none
    slow: bool = False      # skipped by --quick


# The library gadgets in the order of `entries!` in `masked::leakage_harness`; each has the ids
# 2k (3 shares) and 2k + 1 (5 shares).
_LIB = [  # name, inputs, note, max traces per class, slow
    ("refresh_fp", [Var(1)], ""),
    ("mul_fp", [Var(1), Var(1)], ""),
    ("inv_nz", [Var(1, kind="zero")], "x = 0 versus a fixed nonzero x"),
    ("share_bit", [Var(1, kind="bit")], ""),
    ("refresh_u64", [Var(1, 8)], ""),
    ("and_u64", [Var(1, 8), Var(1, 8)], ""),
    ("or_u64", [Var(1, 8), Var(1, 8)], ""),
    ("mux_u64", [Var(1, 8, kind="mask"), Var(1, 8), Var(1, 8)], ""),
    ("mux_bytes", [Var(1, kind="mask"), Var(16), Var(16)], ""),
    ("bitslice", [Var(8)], "8 elements"),
    ("shares_to_bytes", [Var(8)], "8 elements"),
    ("dot", [Var(8), Var(8)], "length 8"),
    ("proj_vec", [Var(8), Var(4)], "2 x 4 matrix times a 4-vector"),
    # 43k / 130k cycles with 3 / 5 shares: the all-pairs test of 2^14 traces per class would
    # need far more memory and time, so it runs on at most 2^12.
    ("zero_check", [Var(4, kind="zero")], "d = 0 versus a fixed nonzero d, 4 bytes", 4096, True),
]
GADGETS = [Gadget(f"{e[0]}/{d}", 2 * k + (d == 5), e[1], note=e[2], d=d,
                  max_traces=e[3] if len(e) > 3 else 0, slow=e[4] if len(e) > 4 else False)
           for k, e in enumerate(_LIB) for d in (3, 5)]
GADGETS += [
    Gadget("ctl_first_order", 2 * len(_LIB), [Var(1)], control=True, note="unmasks the secret in a register"),
    Gadget("ctl_transition", 2 * len(_LIB) + 1, [Var(1)], control=True,
           note="loads share 1 into the register that held share 0 (a pure transition leak)"),
]
BY_NAME = {g.name: g for g in GADGETS}


def class_values(v: Var, rng: np.random.Generator) -> tuple:
    """The fixed secret of each class, as `n` elements of `w` bytes (uint8 array n x w)."""
    def rnd(nonzero=False):
        x = rng.integers(0, 256, size=(v.n, v.w), dtype=np.uint8)
        if nonzero:
            x[x.reshape(v.n, -1).sum(axis=1) == 0, 0] = 1
        return x
    if v.kind == "bit":
        return np.zeros((v.n, v.w), np.uint8), np.ones((v.n, v.w), np.uint8)
    if v.kind == "mask":
        return np.zeros((v.n, v.w), np.uint8), np.full((v.n, v.w), 0xFF, np.uint8)
    if v.kind == "zero":
        return np.zeros((v.n, v.w), np.uint8), rnd(nonzero=True)
    # Light versus heavy bytes: every byte's Hamming weight differs between the classes, so a
    # leak that depends on the weight of an unmasked byte cannot hide behind equal weights.
    light = [x for x in range(256) if bin(x).count("1") <= 2]
    heavy = [x for x in range(256) if bin(x).count("1") >= 6]
    return (rng.choice(light, size=(v.n, v.w)).astype(np.uint8),
            rng.choice(heavy, size=(v.n, v.w)).astype(np.uint8))


# =============================================================================
# ELF loading
# =============================================================================

def load_elf(path: str):
    data = open(path, "rb").read()
    assert data[:4] == b"\x7fELF" and data[4] == 1, "expected a 32-bit ELF"
    (e_phoff, e_shoff) = struct.unpack_from("<II", data, 28)
    (e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx) = struct.unpack_from("<HHHHH", data, 42)
    segs = []
    for i in range(e_phnum):
        p_type, p_off, p_vaddr, _p_paddr, p_filesz, p_memsz = struct.unpack_from("<IIIIII", data, e_phoff + i * e_phentsize)
        if p_type == 1:  # PT_LOAD
            segs.append((p_vaddr, data[p_off:p_off + p_filesz], p_memsz))
    secs = [struct.unpack_from("<IIIIIIIIII", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    syms = {}
    for sh in secs:
        if sh[1] == 2:  # SHT_SYMTAB
            strtab = secs[sh[6]]
            for k in range(sh[5] // 16):
                st_name, st_value, st_size, st_info, _o, _shndx = struct.unpack_from("<IIIBBH", data, sh[4] + 16 * k)
                end = data.index(b"\0", strtab[4] + st_name)
                name = data[strtab[4] + st_name:end].decode()
                if name:
                    syms[name] = (st_value, st_size)
    return segs, syms


def build_harness() -> str:
    env = os.environ.copy()
    env.pop("RUSTFLAGS", None)
    subprocess.run(["cargo", "build", "--release", "--quiet", "--target", TARGET], cwd=HARNESS, env=env, check=True)
    return os.path.join(HARNESS, "target", TARGET, "release", "bivine-leakage-harness")


# =============================================================================
# Emulation and the leakage model
# =============================================================================

_UC_REG = {f"r{i}": getattr(A, f"UC_ARM_REG_R{i}") for i in range(13)}
_UC_REG.update({"lr": A.UC_ARM_REG_LR, "r14": A.UC_ARM_REG_LR, "sb": A.UC_ARM_REG_R9, "sl": A.UC_ARM_REG_R10,
                "fp": A.UC_ARM_REG_R11, "ip": A.UC_ARM_REG_R12})
_HW = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_ADDR_REG = dict(_UC_REG, sp=A.UC_ARM_REG_SP, r13=A.UC_ARM_REG_SP)  # registers an address can use

# Condition codes (for instructions inside IT blocks): flags (N, Z, C, V) -> executes.
_COND = {
    "eq": lambda n, z, c, v: z, "ne": lambda n, z, c, v: not z,
    "hs": lambda n, z, c, v: c, "cs": lambda n, z, c, v: c,
    "lo": lambda n, z, c, v: not c, "cc": lambda n, z, c, v: not c,
    "mi": lambda n, z, c, v: n, "pl": lambda n, z, c, v: not n,
    "vs": lambda n, z, c, v: v, "vc": lambda n, z, c, v: not v,
    "hi": lambda n, z, c, v: c and not z, "ls": lambda n, z, c, v: (not c) or z,
    "ge": lambda n, z, c, v: n == v, "lt": lambda n, z, c, v: n != v,
    "gt": lambda n, z, c, v: (not z) and n == v, "le": lambda n, z, c, v: z or n != v,
    "al": lambda n, z, c, v: True,
}
_INV = {"eq": "ne", "ne": "eq", "hs": "lo", "cs": "cc", "lo": "hs", "cc": "cs", "mi": "pl", "pl": "mi",
        "vs": "vc", "vc": "vs", "hi": "ls", "ls": "hi", "ge": "lt", "lt": "ge", "gt": "le", "le": "gt"}


# Mnemonics that move data over the bus (ARMv7-M has no FPU loads here); `pld`/`pli` are hints.
_MEM_MNEMONICS = ("ldr", "str", "ldm", "stm", "push", "pop", "tbb", "tbh", "ldc", "stc", "swp", "vld", "vst",
                  "vpush", "vpop")


def _mem_access(ins):
    """How an instruction touches memory, decoded once: None, or (kind, size, store, regs, mem, post)
    with kind "one" (ldr/str and variants, ldrd/strd), "tb" (tbb/tbh) or "multi" (ldm/stm/push/pop)."""
    m = ins.mnemonic.split(".")[0]
    regs = [ins.reg_name(op.reg) for op in ins.operands if op.type == capstone.arm.ARM_OP_REG]
    mems = [op for op in ins.operands if op.type == capstone.arm.ARM_OP_MEM]
    if m in ("push", "pop"):
        return ("multi", 4, m == "push", regs, ("sp", "db" if m == "push" else "ia"), False)
    if m[:3] in ("ldm", "stm"):
        mode = m[3:] or "ia"
        down = mode in ("db", "ea") if m.startswith("ldm") else mode in ("db", "fd")
        return ("multi", 4, m.startswith("stm"), regs[1:], (regs[0], "db" if down else "ia"), False)
    if m in ("tbb", "tbh"):
        return ("tb", 1 if m == "tbb" else 2, False, [], mems[0], False)
    if m[:3] in ("ldr", "str") and mems:
        rest = m[3:].replace("ex", "")
        size = 8 if rest.startswith("d") else 1 if "b" in rest else 2 if "h" in rest else 4
        store = m.startswith("str")
        data = regs[1:2] if (store and "ex" in m) else regs[:2] if size == 8 else regs[:1]
        if m.startswith("ldrs"):
            size = -size  # sign-extending load (only the decoder check uses the sign)
        post = ins.operands[-1].type != capstone.arm.ARM_OP_MEM  # `[rn], #imm`: address is rn
        return ("one", size, store, data, mems[0], post)
    return None


def hw32(x: int) -> int:
    return bin(x & 0xFFFF_FFFF).count("1")


class Emu:
    def __init__(self, elf: str):
        self.segs, self.syms = load_elf(elf)
        self.uc = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
        self.uc.mem_map(FLASH, SIZE)
        self.uc.mem_map(RAM, SIZE)
        self.uc.mem_map(SENTINEL, 0x1000)
        for vaddr, blob, memsz in self.segs:
            self.uc.mem_write(vaddr, blob + b"\0" * (memsz - len(blob)))
        self.cs = capstone.Cs(capstone.CS_ARCH_ARM, capstone.CS_MODE_THUMB | capstone.CS_MODE_MCLASS)
        self.cs.detail = True
        self.info = {}
        self.addr = {k: self.syms[k][0] for k in ("BVH_IN", "BVH_OUT", "BVH_POOL")}
        # The hooks stay attached from the start and are gated by `rec`: Unicorn keeps translated
        # blocks across runs, and a block translated while no code hook was attached never calls
        # one later, so hooks added per call would silently skip the instructions of any code
        # that already ran (until the translation cache happens to be flushed).
        # Memory accesses are decoded in the code hook rather than taken from Unicorn memory hooks:
        # with a memory hook attached, Unicorn 2.1 mistranslates the IT-block state after a
        # conditional load or store inside an IT block (it rejected a valid `bne.w` after
        # `ittt eq; ldreq; streq; cmpeq`), so it may also execute such code wrongly without
        # stopping. Every traced run is also replayed on a second emulator without hooks, and
        # the outputs must match (`check_outputs`).
        self.rec = False
        self.uc.hook_add(UC_HOOK_CODE, self._code)
        self.ref = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
        for base in (FLASH, RAM):
            self.ref.mem_map(base, SIZE)
        self.ref.mem_map(SENTINEL, 0x1000)
        for vaddr, blob, memsz in self.segs:
            self.ref.mem_write(vaddr, blob + b"\0" * (memsz - len(blob)))
        self.call("bvh_setup")
        self._start(self.ref, "bvh_setup", 0)

    def _start(self, u, sym: str, arg0: int):
        u.reg_write(A.UC_ARM_REG_SP, STACK_TOP)
        u.reg_write(A.UC_ARM_REG_R0, arg0)
        u.reg_write(A.UC_ARM_REG_LR, SENTINEL | 1)
        u.emu_start((self.syms[sym][0] & ~1) | 1, SENTINEL)

    def call(self, sym: str, arg0: int = 0, record: bool = False, verify: bool = False):
        """Run `sym(arg0)`; with `record`, return the samples. With `verify`, also check every
        decoded memory access against what the instruction did (`_verify`)."""
        self.samples, self.pcs = [], []
        self.pend_dst, self.prev_ops, self.bus, self.it = [], [0, 0], 0, []
        self.rec, self.verify, self.pending = record, verify, None
        try:
            self._start(self.uc, sym, arg0)
        finally:
            self.rec = False
        if not record:
            return None
        if self.pending:
            self._verify(self.uc)
        self._finish()
        return self.samples

    def _verify(self, uc):
        """The previous instruction has executed: each load's destination register must hold the
        value the decoder read at the decoded address, and memory at each decoded store address
        must hold the decoded value. A decoder error cannot pass silently."""
        addr, mem, acc, before = self.pending
        self.pending = None
        kind, size, store, regs, _, _ = mem
        text = self.info[addr][2]
        if store:
            for a, n, _, val in acc:
                got = int.from_bytes(uc.mem_read(a, n), "little")
                if got != val:
                    raise RuntimeError(f"decoder check: {text}: stored {got:#x} at {a:#x}, decoded {val:#x}")
            return
        words = []
        for (a, n, _, _), raw in zip(acc, before):
            v = int.from_bytes(raw, "little")
            if size < 0 and v >> (8 * n - 1):
                v -= 1 << (8 * n)  # sign extension
            words.append(v & 0xFFFF_FFFF)
        if kind == "tb":
            return  # tbb/tbh load into the PC through a doubled offset; covered by the outputs check
        for r, v in zip(regs, words):
            got = (uc.reg_read(A.UC_ARM_REG_PC) & ~1) if r == "pc" else self._reg(uc, r, addr) & 0xFFFF_FFFF
            want = v & ~1 if r == "pc" else v
            if got != want:
                raise RuntimeError(f"decoder check: {text}: {r} = {got:#x} after the load, decoded {want:#x}")

    def write(self, name: str, data: bytes):
        """Write a harness buffer in both emulators."""
        self.uc.mem_write(self.addr[name], data)
        self.ref.mem_write(self.addr[name], data)

    def check_outputs(self, sym: str, arg0: int, what: str):
        """Replay the last call on the hook-free emulator; the outputs must be the same."""
        self._start(self.ref, sym, arg0)
        a = bytes(self.uc.mem_read(self.addr["BVH_OUT"], IN_BYTES))
        b = bytes(self.ref.mem_read(self.addr["BVH_OUT"], IN_BYTES))
        if a != b:
            raise RuntimeError(f"{what}: the traced emulation computed different outputs from the reference "
                               "emulation (an emulator or decoder fault; the trace would be wrong)")

    # One entry per instruction address: written registers, source operands (data buses).
    def _decode(self, addr: int, size: int):
        code = bytes(self.uc.mem_read(addr, size))
        ins = next(self.cs.disasm(code, addr), None)
        if ins is None:
            info = ((), (), f"{addr:#x}: ??", None, None)
        else:
            _, wr = ins.regs_access()
            dst = tuple(_UC_REG[n] for n in (ins.reg_name(r) for r in wr) if n in _UC_REG)
            src = []
            for op in ins.operands:
                if op.type == capstone.arm.ARM_OP_REG and op.access & capstone.CS_AC_READ:
                    n = ins.reg_name(op.reg)
                    if n in _UC_REG:
                        src.append(_UC_REG[n])
            if ins.mnemonic.startswith(("push", "stm", "pop", "ldm", "str", "ldr", "tb")):
                src = []  # their register lists and data go over the memory bus (counted there)
            it = None
            m = ins.mnemonic
            if m.startswith("it") and set(m[2:]) <= {"t", "e"}:
                c = ins.op_str.strip()
                it = [c] + [c if x == "t" else _INV[c] for x in m[2:]]
            mem = _mem_access(ins)
            if mem is None and ins.mnemonic.startswith(_MEM_MNEMONICS):
                raise RuntimeError(f"{addr:#x}: {ins.mnemonic} {ins.op_str}: memory access the decoder "
                                   "does not model (its samples would be missing)")
            info = (dst, tuple(src[:2]), f"{addr:#x}: {ins.mnemonic} {ins.op_str}", it, mem)
        self.info[addr] = info
        return info

    def _finish(self):
        if self.pend_dst:
            vals = self.uc.reg_read_batch([r for r, _ in self.pend_dst])
            for k, ((_, o), n) in enumerate(zip(self.pend_dst, vals)):
                leak = hw32(o ^ n) + hw32(n)
                if k == 0:
                    self.samples[self.main] += leak  # same cycle as the operand buses
                else:
                    self.samples.append(leak)        # one register per cycle (ldm, pop, ldrd)
                    self.pcs.append(self.pcs[self.main])
            self.pend_dst = []

    def _code(self, uc, addr, size, _ud):
        if not self.rec:
            return
        if self.pending:
            self._verify(uc)
        self._finish()
        info = self.info.get(addr) or self._decode(addr, size)
        dst, src, _, it, mem = info
        cond = self.it.pop(0) if self.it else None
        if it:
            self.it = list(it)
        leak = 0
        want = list(src) + list(dst)
        vals = uc.reg_read_batch(want) if want else []
        if src:
            for k, v in enumerate(vals[:len(src)]):
                leak += hw32(v ^ self.prev_ops[k])
                self.prev_ops[k] = v
        self.pend_dst = list(zip(dst, vals[len(src):]))
        self.main = len(self.samples)
        self.samples.append(leak)
        self.pcs.append(addr)
        if mem is None:
            return
        if cond is not None:
            f = uc.reg_read(A.UC_ARM_REG_XPSR)
            if not _COND[cond](bool(f >> 31 & 1), bool(f >> 30 & 1), bool(f >> 29 & 1), bool(f >> 28 & 1)):
                return  # condition failed: no access
        acc = self._accesses(uc, addr, mem)
        if self.verify:
            self.pending = (addr, mem, acc, [bytes(uc.mem_read(a, n)) for a, n, _, _ in acc])
        for a, n, store, val in acc:
            if store:
                old = int.from_bytes(uc.mem_read(a, n), "little")
                word = val << (8 * (a & 3)) if n < 4 else val
                leak = hw32(self.bus ^ word) + hw32(old ^ val)
            else:
                word = int.from_bytes(uc.mem_read(a & ~3, 4), "little")
                leak = hw32(self.bus ^ word)
            self.bus = word & 0xFFFF_FFFF
            self.samples.append(leak)  # one bus transfer per cycle
            self.pcs.append(addr)

    def _reg(self, uc, name: str, addr: int) -> int:
        if name == "pc":
            return addr + 4
        return uc.reg_read(_ADDR_REG[name])

    def _accesses(self, uc, addr: int, mem):
        """(address, size, store, value) of each bus transfer, in order (words for ldrd/strd/ldm)."""
        kind, size, store, regs, where, post = mem
        size = abs(size)
        vals = [self._reg(uc, r, addr) & 0xFFFF_FFFF for r in regs] if store else [0] * max(len(regs), 1)
        if kind == "multi":
            base_name, direction = where
            base = self._reg(uc, base_name, addr)
            start = base - 4 * len(regs) if direction == "db" else base
            return [(start + 4 * k, 4, store, vals[k] if store else 0) for k in range(len(regs))]
        op = where
        bname = self.cs.reg_name(op.mem.base)
        base = self._reg(uc, bname, addr)
        if bname == "pc" and kind != "tb":
            base &= ~3  # literal loads use Align(PC, 4); tbb/tbh use PC itself
        a = base
        if not post:
            if op.mem.index:
                x = self._reg(uc, self.cs.reg_name(op.mem.index), addr)
                sh = op.mem.lshift or (op.shift.value if op.shift.type else 0)
                off = (x << sh) * (-1 if op.subtracted else 1)
            else:
                off = -abs(op.mem.disp) if op.subtracted else op.mem.disp
            a = (base + off) & 0xFFFF_FFFF
        if size == 8:
            return [(a, 4, store, vals[0]), (a + 4, 4, store, vals[1] if len(vals) > 1 else 0)]
        mask = (1 << (8 * size)) - 1
        return [(a, size, store, vals[0] & mask)]



# =============================================================================
# Traces
# =============================================================================

def share_inputs(g: Gadget, secrets: list, rng: np.random.Generator) -> bytes:
    """Input `v`, share `s`, byte `k` at `v * 1280 + s * 256 + k` (up to 5 shares of 256 bytes)."""
    buf = bytearray(IN_BYTES)
    for v, (var, sec) in enumerate(zip(g.vars, secrets)):
        n = var.n * var.w
        shares = [rng.integers(0, 256, n, dtype=np.uint8) for _ in range(g.d - 1)]
        last = sec.reshape(-1).copy()
        for x in shares:
            last ^= x
        for s, arr in enumerate(shares + [last]):
            off = v * 1280 + s * 256
            buf[off:off + n] = arr.tobytes()
    return bytes(buf)


_EMU = None


def _worker_init(elf):
    global _EMU
    _EMU = Emu(elf)


def _run_chunk(job):
    name, cls_secrets, classes, seed = job
    g = BY_NAME[name]
    rng = np.random.default_rng(seed)
    e = _EMU
    rows, pcs = [], None
    for k, c in enumerate(classes):
        e.write("BVH_IN", share_inputs(g, cls_secrets[c], rng))
        e.write("BVH_POOL", rng.integers(0, 256, 1 << 15, dtype=np.uint8).tobytes())
        s = e.call("harness_run", g.hid, record=True, verify=(k == 0))
        e.check_outputs("harness_run", g.hid, name)
        if pcs is None:
            pcs = list(e.pcs)
        elif e.pcs != pcs:
            raise RuntimeError(f"{name}: the instruction sequence depends on the data (not constant time)")
        rows.append(s)
    return np.array(classes, np.uint8), np.array(rows, np.float32), pcs, dict(e.info)


# =============================================================================
# Statistics
# =============================================================================

def threshold(m: int, alpha: float = 1e-3) -> float:
    """Two-sided normal quantile for a family-wise rate `alpha` over `m` statistics."""
    p = alpha / max(m, 1) / 2
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 0.5 * math.erfc(mid / math.sqrt(2)) > p:
            lo = mid
        else:
            hi = mid
    return hi


def welch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ma, mb = a.mean(0), b.mean(0)
    va, vb = a.var(0, ddof=1), b.var(0, ddof=1)
    den = np.sqrt(va / len(a) + vb / len(b))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(den > 0, (ma - mb) / den, np.where(ma != mb, np.inf, 0.0))
    return t


def bivariate(a: np.ndarray, b: np.ndarray, tile: int = 2048):
    """Max |t| over all pairs i < j of the centred-product test, and the worst pairs."""
    n = a.shape[1]
    # float64: the variance below is E[(xy)^2] - E[xy]^2, which cancels badly in float32 when a
    # sample barely varies (float32 once turned a pair of near-binary samples with |t| = 0.4
    # into 56).
    ac = a.astype(np.float64) - a.mean(0, dtype=np.float64)
    bc = b.astype(np.float64) - b.mean(0, dtype=np.float64)
    a2, b2 = ac * ac, bc * bc
    na, nb = len(a), len(b)
    best, worst = 0.0, []
    for i0 in range(0, n, tile):
        for j0 in range(i0, n, tile):
            ai, aj = ac[:, i0:i0 + tile], ac[:, j0:j0 + tile]
            bi, bj = bc[:, i0:i0 + tile], bc[:, j0:j0 + tile]
            ma, mb = ai.T @ aj / na, bi.T @ bj / nb
            va = a2[:, i0:i0 + tile].T @ a2[:, j0:j0 + tile] / na - ma * ma
            vb = b2[:, i0:i0 + tile].T @ b2[:, j0:j0 + tile] / nb - mb * mb
            den = np.sqrt(np.maximum(va, 0) / na + np.maximum(vb, 0) / nb)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.abs(np.where(den > 0, (ma - mb) / den, 0.0))
            if i0 == j0:
                t = np.triu(t, 1)
            k = np.argsort(t, axis=None)[-5:]
            for idx in k:
                ii, jj = np.unravel_index(idx, t.shape)
                worst.append((float(t[ii, jj]), i0 + ii, j0 + jj))
            best = max(best, float(t.max()))
    worst.sort(reverse=True)
    return best, worst[:8]


# =============================================================================
# Driver
# =============================================================================

@dataclass
class Result:
    name: str
    insns: int
    kept: int
    t1: float
    t2u: float
    t2b: float
    th1: float
    th2u: float
    th2b: float
    detail: list = field(default_factory=list)

    @property
    def leaks(self) -> bool:
        return self.t1 > self.th1 or self.t2u > self.th2u or self.t2b > self.th2b


def simulate(pool, g: Gadget, traces: int, seed: int, chunk: int = 256) -> Result:
    rng = np.random.default_rng(seed)
    cls_secrets = [[], []]
    for v in g.vars:
        a, b = class_values(v, rng)
        cls_secrets[0].append(a)
        cls_secrets[1].append(b)
    # interleave the classes (random order), in chunks for the workers
    order = rng.permutation(np.repeat([0, 1], traces)).astype(int)
    jobs = [(g.name, cls_secrets, order[i:i + chunk].tolist(), int(rng.integers(1 << 62)))
            for i in range(0, len(order), chunk)]
    cls, rows, pcs, info = [], [], None, {}
    for c, r, p, inf in pool.imap(_run_chunk, jobs):
        if pcs is None:
            pcs = p
        elif p != pcs:
            raise RuntimeError(f"{g.name}: the instruction sequence depends on the data (not constant time)")
        cls.append(c)
        rows.append(r)
        info.update(inf)
    cls = np.concatenate(cls)
    x = np.concatenate(rows)
    var = x.var(0)
    keep = np.nonzero(var > 0)[0]
    xa, xb = x[cls == 0][:, keep], x[cls == 1][:, keep]
    t1 = np.abs(welch(xa, xb))
    sa, sb = (xa - xa.mean(0)) ** 2, (xb - xb.mean(0)) ** 2
    t2u = np.abs(welch(sa, sb))
    t2b, worst = bivariate(xa, xb)
    m = len(keep)
    res = Result(g.name, len(pcs), m, float(t1.max(initial=0)), float(t2u.max(initial=0)), t2b,
                 threshold(m), threshold(m), threshold(m * (m - 1) // 2))

    def where(k):
        return info[pcs[keep[k]]][2]
    for k in np.argsort(t1)[::-1][:3]:
        if t1[k] > res.th1:
            res.detail.append(f"1st  |t|={t1[k]:9.1f}  {where(k)}")
    for k in np.argsort(t2u)[::-1][:3]:
        if t2u[k] > res.th2u:
            res.detail.append(f"2u   |t|={t2u[k]:9.1f}  {where(k)}")
    for t, i, j in worst[:5]:
        if t > res.th2b:
            res.detail.append(f"2b   |t|={t:9.1f}  {where(i)}  x  {where(j)}")
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--traces", type=int, default=1 << 14, help="traces per class (default 2^14)")
    p.add_argument("--only", action="append", help="gadget name (repeatable)")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--list", action="store_true")
    p.add_argument("--no-build", action="store_true")
    p.add_argument("--quick", action="store_true", help="skip the slow gadgets (zero_check)")
    a = p.parse_args()
    if a.list:
        for g in GADGETS:
            print(f"{g.name:18s} {'(control) ' if g.control else ''}{g.note}")
        return 0
    elf = os.path.join(HARNESS, "target", TARGET, "release", "bivine-leakage-harness") if a.no_build else build_harness()
    todo = [BY_NAME[n] for n in a.only] if a.only else [g for g in GADGETS if not (a.quick and g.slow)]
    ok = True
    with Pool(a.jobs, initializer=_worker_init, initargs=(elf,)) as pool:
        for g in todo:
            t0 = time.time()
            n = min(a.traces, g.max_traces) if g.max_traces else a.traces
            r = simulate(pool, g, n, a.seed + g.hid)
            first = r.t1 > r.th1
            second = r.t2u > r.th2u or r.t2b > r.th2b
            if g.control:
                verdict, bad = ("caught (control)", False) if r.leaks else ("MISSED (control)", True)
            elif first:
                verdict, bad = "LEAK (1st order)", True
            elif second and g.d >= 5:
                verdict, bad = "LEAK (2nd order)", True
            elif second:
                verdict, bad = "2nd order under transitions (expected with 3 shares)", False
            else:
                verdict, bad = "ok", False
            ok &= not bad
            print(f"{g.name:18s} {r.insns:6d} cycles {r.kept:6d} varying | 1st {r.t1:8.1f}/{r.th1:4.1f} | "
                  f"2u {r.t2u:8.1f}/{r.th2u:4.1f} | 2b {r.t2b:8.1f}/{r.th2b:4.1f} | {n} traces | {verdict} "
                  f"({time.time() - t0:.0f} s)", flush=True)
            for d in r.detail:
                print("    " + d)
    print("LEAKAGE SIMULATION PASSED" if ok else "LEAKAGE SIMULATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
