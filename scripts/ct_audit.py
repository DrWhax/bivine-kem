#!/usr/bin/env python3
"""Constant-time rules for emitted assembly (condition 1 of analysis/f256_evaluation.md).

The design and results are in bench/f256_kernels/condition4.md, Section 5. Seven enforced rules,
applied per function to the `--emit=asm` output of rustc for x86_64 (AT&T syntax), aarch64
(Mach-O and ELF) and thumbv7m:

  A  No memory access whose address depends on loaded data. A register becomes *data* when it is
     written by a narrow load (8/16-bit: movzbl, ldrb, ldrh, ...), a byte or halfword extension
     of a register (movzbl %dil, uxtb, and #0xff), or an extraction from a vector register
     (pextrb, umov, fmov w, movd/movq xmm -> gpr, pmovmskb). The mark propagates through every
     instruction that writes a general register from a marked source, and through the flags:
     a compare of marked data marks the flags, and an instruction that reads them into a result
     (adc, sbb, setcc, cmov, csel, cset, cinc, and on Thumb every instruction of an IT block)
     marks its destination, so `f += (b < 251) as usize; out[f] = ...` is caught. The analysis is
     a dataflow fixpoint over each function's control-flow graph (marks merge at joins, so a
     marked value carried around a loop is caught). A call clears the caller-saved registers
     (the callee is audited on its own). Any load or store whose base or index register is
     marked is a finding: the signature of every table lookup (log/exp multiplication, S-boxes).
     Full-width loads (pointers, counters, words) and byte loads from a fixed address (a static
     flag or constant: secrets reach these crates as arguments, never as statics) are not marked.
  B  No gather instructions (vpgather*, vgather*).
  C  No 256- or 512-byte read-only table referenced from code (the log/exp shape), unless
     allow-listed. Rule A decides whether a referenced table is indexed by data; rule C catches
     a lookup whose index arrives in an argument register and was never loaded in the function.
  D  Cortex-M3 only: no load or store predicated on marked flags inside an IT block (its bus
     access is skipped when the condition fails, so its timing depends on the condition).
     Predicated loads and stores on unmarked flags (a length or a counter) are counted and
     allowed, as are predicated data-processing instructions (1 cycle either way, Cortex-M3 TRM).

  E  No conditional branch on one bit (other than bit 0) of data: `tbz`/`tbnz #k`, `test $2^k`
     or `bt $k` then `jcc`, Thumb `tst #2^k` then `beq`/`bne` or `lsls #(31-k)` then `bmi`/`bcs`.
     That is what LLVM's select-to-branch optimization makes of a masked select
     (`a & 0u8.wrapping_sub(bit)`); public booleans are tested on bit 0.

Every other branch on data is counted and printed, not enforced. Rule A follows data flow, not
control dependence: an index that changes only under a branch on data (`if b < 251 { out[f] = b;
f += 1 }`) is not marked, and the branch is the leak. Memory is not tracked, so a public flag that
is spilled to the stack and reloaded as a byte comes back marked; that makes the general rule too
imprecise to enforce without exceptions tied to register allocation.

  F  x86 only: no shift or rotate (SHL, SHR, SAR, ROL, ROR, SHLD, SHRD) whose count register is
     marked. Intel's USER_DOITM specification (rev. 1.0, Section 3.1.3) allows an effective count
     of zero to take a different time from a nonzero one even with DOITM set.
  G  x86 only: every data instruction is on Intel's list of data operand independent timing
     instructions (X86_DOIT; control flow, traps and hints are not data instructions). An
     instruction off the list, such as BSR, POPCNT, LZCNT, PDEP or CDQE, may take a time that
     depends on its operands even with DOITM set; one on public data needs an allow-list entry.
     Two readings of the list are built in: a VEX form of a listed SSE move or XOR (VMOVUPS) is
     that instruction, and a floating-point-domain bit move or logic instruction (UNPCKHPS,
     MOVLHPS, ANDPS, ...) is its listed integer twin (PUNPCKHDQ, PUNPCKLQDQ, PAND, ...).

PSHUFB/VPSHUFB, VPERMB, TBL/TBX and VGF2P8MULB take their table in a register and need no rule.

`python3 scripts/ct_audit.py --self-test [--target T]` compiles a deliberately bad crate (a log/exp
GF(2^8) multiply over slices, the same with byte arguments, an S-box lookup, a compaction whose
index depends on data only through the flags, a branch on bit 2 of a loaded byte, a store
predicated on a loaded byte (Thumb) and an AVX2 gather (x86)) and requires the expected rule to
fire on each, and no rule on a constant-time multiply, so that a broken parser cannot look like a
pass.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

# =============================================================================
# Symbols
# =============================================================================

_LEGACY = re.compile(r"_?_ZN((?:\d+[^\d][^E]*?)+)E")


_V0_CONST = re.compile(r"K(?:p|[a-z]n?[0-9a-f]*_)")


def _demangle_v0(s: str) -> str:
    """Identifiers of a v0-mangled path (`_R...`), joined with `::` (crate hashes dropped)."""
    out, i = [], 0
    while i < len(s):
        # A const generic argument (`K` + basic type + hex value + `_`, e.g. `Kj5_` for 5usize),
        # or the placeholder `Kp`: skip it, or its value would be read as an identifier length.
        m = _V0_CONST.match(s, i)
        if m:
            i = m.end()
            continue
        if s[i].isdigit():
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            n = int(s[i:j])
            k = j + (1 if j < len(s) and s[j] == "_" else 0)
            ident = s[k:k + n]
            if n and len(ident) == n and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ident):
                out.append(ident)
                i = k + n
                continue
            i = j
        else:
            i += 1
    return "::".join(out) if out else s


def demangle(sym: str) -> str:
    """Readable path for Rust symbols: legacy (`_ZN..E`) or, heuristically, v0 (`_R..`)."""
    s = sym.lstrip("_")
    if s.startswith("R") and len(s) > 1 and s[1] in "INMXYCsBv":
        body = re.sub(r"C(s[0-9A-Za-z]*_)", "C", s[1:])
        body = re.sub(r"(M|X|Y)s[0-9A-Za-z]*_", r"\1", body)
        body = re.sub(r"B[0-9A-Za-z]*_", "", body)
        return _demangle_v0(body)
    if not s.startswith("ZN"):
        return sym
    i, parts = 2, []
    while i < len(s) and s[i].isdigit():
        j = i
        while j < len(s) and s[j].isdigit():
            j += 1
        n = int(s[i:j])
        parts.append(s[j:j + n])
        i = j + n
    if parts and re.fullmatch(r"h[0-9a-f]{16}", parts[-1]):
        parts.pop()
    out = "::".join(parts)
    for a, b in (("$LT$", "<"), ("$GT$", ">"), ("$u20$", " "), ("$u7b$", "{"), ("$u7d$", "}"),
                 ("$C$", ","), ("$RF$", "&"), ("$BP$", "*"), ("..", "::"), ("$u27$", "'"),
                 ("$u5b$", "["), ("$u5d$", "]"), ("$u3b$", ";")):
        out = out.replace(a, b)
    return out


def is_local_label(name: str) -> bool:
    return bool(re.match(r"^(\.L|L[A-Z_a-z]|Ltmp|LBB|lCPI|LCPI|ltmp|\$|\.Ltmp)", name)) or name.startswith(".")


# =============================================================================
# Parsing
# =============================================================================

@dataclass
class Insn:
    op: str
    ops: list
    text: str


@dataclass
class Func:
    name: str
    insns: list = field(default_factory=list)
    refs: set = field(default_factory=set)  # data symbols referenced


def split_operands(s: str) -> list:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _data_size(directive: str, args: str, isa: str) -> int:
    d = directive.lower()
    items = len(split_operands(args)) if args.strip() else 0
    if d in (".byte", ".1byte"):
        return items
    if d in (".short", ".2byte", ".hword", ".value"):
        return 2 * items
    if d == ".word":
        return (2 if isa == "x86" else 4) * items
    if d in (".long", ".4byte", ".int"):
        return 4 * items
    if d in (".quad", ".8byte", ".xword"):
        return 8 * items
    if d in (".zero", ".space", ".skip"):
        try:
            return int(split_operands(args)[0], 0)
        except (ValueError, IndexError):
            return 0
    if d in (".ascii", ".asciz", ".string"):
        m = re.match(r'\s*"(.*)"\s*$', args)
        if not m:
            return 0
        body = m.group(1)
        n = len(re.sub(r'\\([0-7]{1,3}|x[0-9a-fA-F]+|.)', "x", body))
        return n + (1 if d in (".asciz", ".string") else 0)
    return 0


X86_PREFIXES = {"rep", "repe", "repz", "repne", "repnz", "lock", "notrack", "data16", "data32",
                "addr32", "cs", "ds", "es", "fs", "gs", "ss", "xacquire", "xrelease", "bnd"}


def parse(lines: list, isa: str):
    """Functions (code symbols with their instructions and data references) and data symbol sizes."""
    funcs, sizes = [], {}
    cur_fn = None
    in_text = True
    cur_data = None
    size_dir = {}
    for raw in lines:
        line = raw.split("//")[0].rstrip() if isa != "x86" else raw.split("#")[0].rstrip()
        if isa == "thumb":
            line = line.split("@")[0].rstrip()
        s = line.strip()
        if not s:
            continue
        if s.startswith(".section") or s in (".text", ".data", ".bss") or s.startswith(".text") or s.startswith(".data"):
            name = s.split(None, 1)[1] if " " in s or "\t" in s else s
            low = name.lower()
            in_text = ("__text" in low or low.startswith(".text") or s == ".text") and "__const" not in low
            cur_data = None
            continue
        if s.startswith(".size"):
            parts = split_operands(s[5:])
            if len(parts) == 2:
                try:
                    size_dir[parts[0].strip()] = int(parts[1], 0)
                except ValueError:
                    pass
            continue
        if line[0] not in " \t" and s.endswith(":"):
            name = s[:-1].strip('"')
            if in_text:
                if not is_local_label(name):
                    cur_fn = Func(name)
                    funcs.append(cur_fn)
                elif cur_fn is not None and not re.match(r"^\.?L(loh|tmp|func_begin|func_end|exception|cfi|set)\d*$", name):
                    cur_fn.insns.append(Insn(":label", [name], name))
            else:
                cur_data = name
                sizes.setdefault(name, 0)
            continue
        if s.startswith("."):
            parts = s.split(None, 1)
            d, args = parts[0], (parts[1] if len(parts) > 1 else "")
            if not in_text and cur_data is not None:
                sizes[cur_data] += _data_size(d, args, isa)
            elif in_text and cur_fn is not None and d.lower() in (".long", ".word", ".quad", ".xword"):
                for a in split_operands(args):  # literal pools inside code (thumb)
                    m = re.match(r"([A-Za-z_.$][\w.$]*)", a)
                    if m:
                        cur_fn.refs.add(m.group(1))
            continue
        if not in_text or cur_fn is None:
            continue
        parts = s.split(None, 1)
        # x86 prefixes: `rep bsfq` is tzcnt, `lock xaddq`, `notrack jmpq *%rax`.
        while isa == "x86" and len(parts) > 1 and parts[0].lower() in X86_PREFIXES:
            parts = parts[1].split(None, 1)
        op = parts[0].lower()
        ops = split_operands(parts[1]) if len(parts) > 1 else []
        cur_fn.insns.append(Insn(op, ops, s))
        for o in ops:
            for m in re.finditer(r"([A-Za-z_.$][\w.$]*)(?:@PAGE(?:OFF)?|@GOTPCREL|\(%rip\))", o):
                cur_fn.refs.add(m.group(1))
            m = re.search(r":(?:lo12|lower16|upper16):([A-Za-z_.$][\w.$]*)", o)
            if m:
                cur_fn.refs.add(m.group(1))
            if isa == "aarch64" and op == "adrp":
                cur_fn.refs.add(o.split("@")[0])
            if isa == "x86" and o.startswith("$") and re.match(r"\$[A-Za-z_.]", o):
                cur_fn.refs.add(o[1:])
    for k, v in size_dir.items():
        sizes[k] = v
    return funcs, sizes


# =============================================================================
# Registers
# =============================================================================

_X86_GPR = {}
for full, names in {
    "rax": ["rax", "eax", "ax", "al", "ah"], "rbx": ["rbx", "ebx", "bx", "bl", "bh"],
    "rcx": ["rcx", "ecx", "cx", "cl", "ch"], "rdx": ["rdx", "edx", "dx", "dl", "dh"],
    "rsi": ["rsi", "esi", "si", "sil"], "rdi": ["rdi", "edi", "di", "dil"],
    "rbp": ["rbp", "ebp", "bp", "bpl"], "rsp": ["rsp", "esp", "sp", "spl"],
}.items():
    for n in names:
        _X86_GPR[n] = full
for i in range(8, 16):
    for suf in ("", "d", "w", "b"):
        _X86_GPR[f"r{i}{suf}"] = f"r{i}"


def x86_reg(tok: str):
    if tok.startswith("%"):
        return _X86_GPR.get(tok[1:].lower())
    return None


def x86_mem_regs(op: str):
    """Base and index registers of an AT&T memory operand, or None if not a memory operand."""
    m = re.search(r"\(([^)]*)\)\s*$", op)
    if not m or op.startswith("$"):
        return None
    regs = []
    for part in m.group(1).split(","):
        r = x86_reg(part.strip())
        if r:
            regs.append(r)
    return regs


def arm_reg(tok: str, isa: str):
    t = tok.strip().lower().rstrip("!")
    if isa == "aarch64":
        m = re.fullmatch(r"[xw](\d+)", t)
        if m:
            return "x" + m.group(1)
        return None
    m = re.fullmatch(r"r(\d+)", t)
    if m:
        return "r" + m.group(1)
    return {"ip": "r12", "fp": "r11", "lr": "lr"}.get(t)


def arm_mem_regs(op: str, isa: str):
    if not op.startswith("["):
        return None
    inner = op.strip().rstrip("!").strip("[]")
    regs = []
    for part in split_operands(inner):
        r = arm_reg(part.split()[0] if part.split() else part, isa)
        if r:
            regs.append(r)
    return regs


# =============================================================================
# Rule A: taint analysis over the control-flow graph
# =============================================================================

X86_NARROW_LOAD = re.compile(r"movz[bw][wlq]?|movs[bw][wlq]?|movb|movw")
X86_EXTRACT = re.compile(r"v?pextr[bwdq]|v?pmovmskb|v?movmskp[sd]|kmov[bwdq]")
X86_NOWRITE = re.compile(r"cmp.*|test.*|bt[a-z]*|j[a-z]+|call[a-z]*|ret[a-z]*|push[a-z]*|nop[a-z]*|prefetch.*|ud2|int3|lfence|mfence|sfence|cpuid|rdtsc|vzeroupper|vzeroall|pause|endbr64")
# Instructions that read the flags into a data result, and those that write the flags (with the
# taint of their operands): `f += (b < 251) as usize` is `cmp; adc` or `cmp; setb; add`.
X86_FLAG_READ = re.compile(r"adc[a-z]?|sbb[a-z]?|set[a-z]+|cmov[a-z]+|rc[lr][a-z]?|adcx|adox")
X86_FLAG_WRITE = re.compile(r"(cmp|test|add|adc|sub|sbb|and|or|xor|neg|inc|dec|sh[lr]|sa[lr]|ro[lr]|rc[lr]|imul|mul|bt[a-z]*|bs[fr]|lzcnt|tzcnt|popcnt|andn|blsi|blsr|blsmsk|bextr|bzhi)[a-z]?|v?u?comis[sd]|v?ptest|kortest[bwdq]|ktest[bwdq]")
X86_MOVLIKE = re.compile(r"mov[a-z]*|lea[a-z]*|pop[a-z]*|set[a-z]+|bswap[a-z]*|cvt.*|blsi.*|bzhi.*|pdep.*|pext[a-z]?|shlx|shrx|sarx|rorx|andn|bs[fr][wlq]?|tzcnt[wlq]?|lzcnt[wlq]?|popcnt[wlq]?")


def _single_bit(v: int) -> bool:
    """A mask of one bit other than bit 0 (bit 0 is how a bool is tested)."""
    return v > 1 and v & (v - 1) == 0


def _imm(tok: str):
    try:
        return int(tok.strip().lstrip("$#"), 0)
    except ValueError:
        return None


def _x86_bit_test(op: str, ops: list, taint: set):
    """`test $2^k, %r` (the bit in ZF: "Z") or `bt $k, %r` (in CF: "C"), k >= 1, of marked data;
    None otherwise."""
    narrow_mem = re.fullmatch(r"(test|bt)[bw]", op) and len(ops) == 2 and x86_mem_regs(ops[1]) is not None
    if len(ops) != 2 or not (x86_reg(ops[1]) in taint or narrow_mem):
        return None
    v = _imm(ops[0]) if ops[0].startswith("$") else None
    if v is None:
        return None
    if op.startswith("test"):
        return "Z" if _single_bit(v & 0xFFFFFFFFFFFFFFFF) else None
    return "C" if re.fullmatch(r"bt[wlq]?", op) and v >= 1 else None


def step_x86(ins: Insn, taint: set, ctx: dict) -> list:
    """Apply one instruction to the taint set; return the rule A findings it causes."""
    op, ops, hits = ins.op, ins.ops, []
    # Rule F: a shift or rotate by a data-dependent count. Intel's USER_DOITM specification
    # (rev. 1.0, Section 3.1.3) allows an effective count of zero to take a different time from a
    # nonzero one for SAL/SHL, SAR, SHR, SHLD, SHRD, ROL and ROR, even with DOITM set.
    if re.fullmatch(r"(shl|shr|sar|sal|rol|ror|shld|shrd)[bwlq]?", op) and ops and ops[0] == "%cl" and "rcx" in taint:
        hits.append(("F", ins.text, None, None))
    if op.startswith("call"):
        # The callee is audited on its own. Its return value and every caller-saved register
        # are new values (SysV: rax, rcx, rdx, rsi, rdi, r8-r11); a byte result that is used
        # as an index is still caught by the zero extension (movzbl %al) that follows it.
        taint.difference_update(("rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"))
        return hits
    sym = ctx.setdefault("sym", {})
    for o in ops:
        regs = x86_mem_regs(o)
        if regs and any(r in taint for r in regs) and not op.startswith(("lea", "nop", "prefetch")):
            m = re.match(r"([A-Za-z_.$][\w.$]*)\(", o)
            hits.append(("A", ins.text, m.group(1) if m else next((sym[r] for r in regs if r in sym), None), None))
    flags_in = "flags" in taint
    if re.fullmatch(r"j(?!mp)[a-z]+", op):
        reads = {"Z": ("je", "jne", "jz", "jnz"), "C": ("jb", "jae", "jc", "jnc", "jnb", "jnae")}
        if op in reads.get(ctx.get("bitflags") or "", ()):
            hits.append(("E", ins.text, None, ctx.get("last_flag_insn")))
        elif flags_in:
            hits.append(("branch", ins.text, None, ctx.get("last_flag_insn")))
    if X86_FLAG_WRITE.fullmatch(op):
        ctx["last_flag_insn"] = ins.text
        ctx["bitflags"] = _x86_bit_test(op, ops, taint)
        # Operand taint: registers, and for a memory operand the loaded value is not tracked, so
        # only registers count. RMW ops include the destination.
        regs = [x86_reg(o) for o in ops]
        t_f = any(r in taint for r in regs if r) or (op.startswith(("adc", "sbb", "rcl", "rcr")) and flags_in)
        # a byte/word compare or test of memory reads loaded data (as movzbl would)
        t_f = t_f or bool(re.fullmatch(r"(cmp|test|bt)[bw]", op) and any(x86_mem_regs(o) is not None for o in ops))
        if re.fullmatch(r"xor[a-z]?|sub[a-z]?", op) and len(ops) == 2 and regs[0] and regs[0] == regs[1]:
            t_f = False  # zeroing idiom: constant flags
        (taint.add if t_f else taint.discard)("flags")
    if not ops or X86_NOWRITE.fullmatch(op):
        return hits
    dst = x86_reg(ops[-1])
    if dst is not None and X86_FLAG_READ.fullmatch(op) and flags_in:
        taint.add(dst)
        sym.pop(dst, None)
        return hits
    if dst is not None:
        m = re.match(r"([A-Za-z_.$][\w.$]*)\(%rip\)", ops[0]) if op.startswith("lea") else None
        if m:
            sym[dst] = m.group(1)
        else:
            sym.pop(dst, None)
    if op in ("mul", "mulq", "mull", "imul", "imulq", "imull") and len(ops) == 1:
        t = (x86_reg(ops[0]) in taint) or ("rax" in taint)
        for r in ("rax", "rdx"):
            (taint.add if t else taint.discard)(r)
        return hits
    if op in ("cltq", "cqto", "cltd", "cwtl"):
        (taint.add if "rax" in taint else taint.discard)("rdx")
        return hits
    if dst is None:
        return hits
    srcs = []
    for o in ops[:-1]:
        r = x86_reg(o)
        if r:
            srcs.append(r)
        mr = x86_mem_regs(o)
        if mr and op.startswith("lea"):
            srcs.extend(mr)
    # A byte read from a fixed address (`sym(%rip)`: a static flag or constant) is not a source:
    # secrets reach these crates as arguments, never as statics.
    narrow_mem = (X86_NARROW_LOAD.fullmatch(op) and len(ops) == 2 and x86_mem_regs(ops[0]) is not None
                  and not re.fullmatch(r"[A-Za-z_.$][\w.$]*(\+\d+)?\(%rip\)", ops[0]))
    narrow_reg = re.fullmatch(r"movz[bw][wlq]?|movs[bw][wlq]?", op) and len(ops) == 2 and x86_reg(ops[0])
    extract = X86_EXTRACT.fullmatch(op) or (re.fullmatch(r"v?mov[dq]", op) and ops[0].startswith("%xmm"))
    if narrow_mem or narrow_reg or extract:
        taint.add(dst)
        return hits
    if re.fullmatch(r"(xor|sub|sbb)[a-z]?", op) and len(ops) == 2 and x86_reg(ops[0]) == dst and not (op.startswith("sbb") and flags_in):
        taint.discard(dst)  # zeroing idiom
        return hits
    rmw = not X86_MOVLIKE.fullmatch(op) or op.startswith("cmov") or op in ("movb", "movw")
    if op.startswith("imul") and len(ops) == 3:
        rmw = False  # `imul $imm, src, dst` overwrites dst without reading it
    t = any(r in taint for r in srcs) or (rmw and dst in taint)
    (taint.add if t else taint.discard)(dst)
    return hits


# Intel's list of data operand independent timing instructions ("Data Operand Independent Timing
# Instructions", updated 2026-02-23), flattened to mnemonics. Rule G requires every data
# instruction of an x86 function to be on it.
X86_DOIT = frozenset("""
    ADC ADCX ADD ADOX AESDEC AESDECLAST AESENC AESENCLAST AESIMC AESKEYGENASSIST AND ANDN BSWAP BT
    BTC BTR BTS CMOVB CMOVBE CMOVL CMOVLE CMOVNB CMOVNBE CMOVNL CMOVNLE CMOVNO CMOVNP CMOVNS CMOVNZ
    CMOVO CMOVP CMOVS CMOVZ CMP CQO DEC GF2P8AFFINEINVQB GF2P8AFFINEQB GF2P8MULB IMUL INC KADDB
    KADDD KADDQ KADDW KANDB KANDD KANDNB KANDND KANDNQ KANDNW KANDQ KANDW KMOVB KMOVD KMOVQ KMOVW
    KNOTB KNOTD KNOTQ KNOTW KORB KORD KORQ KORTESTB KORTESTD KORTESTQ KORTESTW KORW KSHIFTLB
    KSHIFTLD KSHIFTLQ KSHIFTLW KSHIFTRB KSHIFTRD KSHIFTRQ KSHIFTRW KTESTB KTESTD KTESTQ KTESTW
    KUNPCKBW KUNPCKDQ KUNPCKWD KXNORB KXNORD KXNORQ KXNORW KXORB KXORD KXORQ KXORW LDDQU LEA MOV
    MOVAPS MOVD MOVDDUP MOVDQ2Q MOVDQA MOVDQU MOVNTDQ MOVNTDQA MOVQ MOVSB MOVSD MOVSHDUP MOVSLDUP
    MOVSQ MOVSS MOVSW MOVSX MOVSXD MOVUPS MOVZX MPSADBW MUL MULX NEG NOT OR PABSB PABSD PABSW
    PACKSSDW PACKSSWB PACKUSDW PACKUSWB PADDB PADDD PADDQ PADDSB PADDSW PADDUSB PADDUSW PADDW
    PALIGNR PAND PANDN PAVGB PAVGW PBLENDVB PBLENDW PCLMULQDQ PCMPEQB PCMPEQD PCMPEQQ PCMPEQW
    PCMPGTB PCMPGTD PCMPGTQ PCMPGTW PEXTRB PEXTRD PEXTRQ PEXTRW PHADDD PHADDSW PHADDW PHMINPOSUW
    PHSUBD PHSUBSW PHSUBW PINSRB PINSRD PINSRQ PINSRW PMADDUBSW PMADDWD PMAXSB PMAXSW PMAXUB PMAXUD
    PMAXUW PMINSB PMINSW PMINUB PMINUD PMINUW PMOVMSKB PMOVSXBD PMOVSXBQ PMOVSXBW PMOVSXDQ PMOVSXWD
    PMOVSXWQ PMOVZXBD PMOVZXBQ PMOVZXBW PMOVZXDQ PMOVZXWD PMOVZXWQ PMULDQ PMULHRSW PMULHUW PMULHW
    PMULLD PMULLW PMULUDQ POP POR PSADBW PSHUFB PSHUFD PSHUFHW PSHUFLW PSIGNB PSIGND PSIGNW PSLLD
    PSLLDQ PSLLQ PSLLW PSRAD PSRAW PSRLD PSRLDQ PSRLQ PSRLW PSUBB PSUBD PSUBQ PSUBSB PSUBSW PSUBUSB
    PSUBUSW PSUBW PTEST PUNPCKHBW PUNPCKHDQ PUNPCKHQDQ PUNPCKHWD PUNPCKLBW PUNPCKLDQ PUNPCKLQDQ
    PUNPCKLWD PUSH PXOR REP_MOVSB REP_MOVSD REP_MOVSW REP_STOSB REP_STOSD REP_STOSW ROL ROR RORX
    SAR SBB SETB SETBE SETL SETLE SETNB SETNBE SETNL SETNLE SETNO SETNP SETNS SETNZ SETO SETP SETS
    SETZ SHA1MSG1 SHA1MSG2 SHA1NEXTE SHA1RNDS4 SHA256MSG1 SHA256MSG2 SHA256RNDS2 SHL SHLD SHLX SHR
    SHRD SHRX SUB TEST VAESDEC VAESDECLAST VAESENC VAESENCLAST VAESIMC VAESKEYGENASSIST VALIGND
    VALIGNQ VBLENDMPD VBLENDMPS VBROADCASTF128 VBROADCASTF32X2 VBROADCASTF32X4 VBROADCASTF32X8
    VBROADCASTF64X2 VBROADCASTF64X4 VBROADCASTI128 VBROADCASTI32X2 VBROADCASTI32X4 VBROADCASTI32X8
    VBROADCASTI64X2 VBROADCASTI64X4 VBROADCASTSD VBROADCASTSS VCOMPRESSPD VCOMPRESSPS VDBPSADBW
    VEXPANDPD VEXPANDPS VEXTRACTF128 VEXTRACTF32X4 VEXTRACTF32X8 VEXTRACTF64X2 VEXTRACTF64X4
    VEXTRACTI128 VEXTRACTI32X4 VEXTRACTI32X8 VEXTRACTI64X2 VEXTRACTI64X4 VGF2P8AFFINEINVQB
    VGF2P8AFFINEQB VGF2P8MULB VINSERTF128 VINSERTF32X4 VINSERTF32X8 VINSERTF64X2 VINSERTF64X4
    VINSERTI128 VINSERTI32X4 VINSERTI32X8 VINSERTI64X2 VINSERTI64X4 VLDDQU VMOVD VMOVDDUP VMOVDQA
    VMOVDQA32 VMOVDQA64 VMOVDQU VMOVDQU16 VMOVDQU32 VMOVDQU64 VMOVDQU8 VMOVNTDQ VMOVNTDQA VMOVQ
    VMOVSD VMOVSHDUP VMOVSLDUP VMPSADBW VPABSB VPABSD VPABSQ VPABSW VPACKSSDW VPACKSSWB VPACKUSDW
    VPACKUSWB VPADDB VPADDD VPADDQ VPADDSB VPADDSW VPADDUSB VPADDUSW VPADDW VPALIGNR VPAND VPANDD
    VPANDN VPANDND VPANDNQ VPANDQ VPAVGB VPAVGW VPBLENDD VPBLENDMB VPBLENDMD VPBLENDMQ VPBLENDMW
    VPBLENDVB VPBLENDW VPBROADCASTB VPBROADCASTD VPBROADCASTMB2Q VPBROADCASTMW2D VPBROADCASTQ
    VPBROADCASTW VPCLMULQDQ VPCMPB VPCMPEQB VPCMPEQD VPCMPEQQ VPCMPEQW VPCMPGTB VPCMPGTD VPCMPGTQ
    VPCMPGTW VPCMPQ VPCMPUB VPCMPUD VPCMPUQ VPCMPUW VPCMPW VPERM2F128 VPERM2I128 VPERMD VPERMI2D
    VPERMI2PD VPERMI2PS VPERMI2Q VPERMI2W VPERMILPD VPERMILPS VPERMPD VPERMPS VPERMQ VPERMT2D
    VPERMT2PD VPERMT2PS VPERMT2Q VPERMT2W VPERMW VPEXTRB VPEXTRD VPEXTRQ VPEXTRW VPHADDD VPHADDSW
    VPHADDW VPHMINPOSUW VPHSUBD VPHSUBSW VPHSUBW VPINSRB VPINSRD VPINSRQ VPINSRW VPLZCNTD VPLZCNTQ
    VPMADD52HUQ VPMADD52LUQ VPMADDUBSW VPMADDWD VPMAXSB VPMAXSQ VPMAXSW VPMAXUB VPMAXUD VPMAXUQ
    VPMAXUW VPMINSB VPMINSQ VPMINSW VPMINUB VPMINUD VPMINUQ VPMINUW VPMOVB2M VPMOVD2M VPMOVDB
    VPMOVDW VPMOVM2B VPMOVM2D VPMOVM2Q VPMOVM2W VPMOVMSKB VPMOVQ2M VPMOVQB VPMOVQD VPMOVQW VPMOVSDB
    VPMOVSDW VPMOVSQB VPMOVSQD VPMOVSQW VPMOVSWB VPMOVSXBD VPMOVSXBQ VPMOVSXBW VPMOVSXDQ VPMOVSXWD
    VPMOVSXWQ VPMOVUSDB VPMOVUSDW VPMOVUSQB VPMOVUSQD VPMOVUSQW VPMOVUSWB VPMOVW2M VPMOVWB
    VPMOVZXBD VPMOVZXBQ VPMOVZXBW VPMOVZXDQ VPMOVZXWD VPMOVZXWQ VPMULDQ VPMULHRSW VPMULHUW VPMULHW
    VPMULLD VPMULLQ VPMULLW VPMULUDQ VPOR VPORD VPORQ VPROLD VPROLQ VPROLVD VPROLVQ VPRORD VPRORQ
    VPRORVD VPRORVQ VPSADBW VPSHLDD VPSHLDQ VPSHLDVD VPSHLDVQ VPSHLDVW VPSHLDW VPSHRDD VPSHRDQ
    VPSHRDVD VPSHRDVQ VPSHRDVW VPSHRDW VPSHUFB VPSHUFD VPSHUFHW VPSHUFLW VPSIGNB VPSIGND VPSIGNW
    VPSLLD VPSLLDQ VPSLLQ VPSLLVD VPSLLVQ VPSLLVW VPSLLW VPSRAD VPSRAQ VPSRAVD VPSRAVQ VPSRAVW
    VPSRAW VPSRLD VPSRLDQ VPSRLQ VPSRLVD VPSRLVQ VPSRLVW VPSRLW VPSUBB VPSUBD VPSUBQ VPSUBSB
    VPSUBSW VPSUBUSB VPSUBUSW VPSUBW VPTERNLOGD VPTERNLOGQ VPTEST VPTESTMB VPTESTMD VPTESTMQ
    VPTESTMW VPTESTNMB VPTESTNMD VPTESTNMQ VPTESTNMW VPUNPCKHBW VPUNPCKHDQ VPUNPCKHQDQ VPUNPCKHWD
    VPUNPCKLBW VPUNPCKLDQ VPUNPCKLQDQ VPUNPCKLWD VPXOR VPXORD VPXORQ VSHUFF32X4 VSHUFF64X2
    VSHUFI32X4 VSHUFI64X2 VZEROALL VZEROUPPER XOR XORPS
""".split())

_X86_CC = {"e": "Z", "z": "Z", "ne": "NZ", "nz": "NZ", "a": "NBE", "nbe": "NBE", "ae": "NB", "nb": "NB",
           "nc": "NB", "b": "B", "c": "B", "nae": "B", "be": "BE", "na": "BE", "g": "NLE", "nle": "NLE",
           "ge": "NL", "nl": "NL", "l": "L", "nge": "L", "le": "LE", "ng": "LE", "s": "S", "ns": "NS",
           "o": "O", "no": "NO", "p": "P", "pe": "P", "np": "NP", "po": "NP"}
# Not data instructions: control flow, traps and hints (branches on data are rule E or measured).
X86_NOT_DATA = re.compile(r"j[a-z]+|call[a-z]*|ret[a-z]*|ud2|int3|nop[a-z]*|endbr64|pause|lock|rep[a-z]*")


# Floating-point-domain instructions that only move or combine bits, mapped to the integer
# instruction on the list that computes the same result. LLVM's execution-domain pass swaps these
# freely (an integer unpack becomes UNPCKHPS or MOVLHPS next to MOVAPS loads). None of them does
# floating-point arithmetic, so the MXCSR and denormal effects that keep FP arithmetic off the list
# do not apply; Intel itself lists the FP-domain MOVAPS, MOVUPS and XORPS.
_X86_FP_TWIN = {
    "UNPCKLPS": "PUNPCKLDQ", "UNPCKHPS": "PUNPCKHDQ", "UNPCKLPD": "PUNPCKLQDQ", "UNPCKHPD": "PUNPCKHQDQ",
    "MOVLHPS": "PUNPCKLQDQ", "MOVHLPS": "PUNPCKHQDQ", "ANDPS": "PAND", "ANDPD": "PAND",
    "ANDNPS": "PANDN", "ANDNPD": "PANDN", "ORPS": "POR", "ORPD": "POR", "XORPD": "PXOR",
    "MOVAPD": "MOVDQA", "MOVUPD": "MOVDQU",
}


def x86_doit_name(op: str) -> str | None:
    """The DOIT-list mnemonic an AT&T mnemonic stands for, or None if it is not on the list. AT&T
    size suffixes and condition-code aliases are undone (`movzbl` is MOVZX, `cmovneq` CMOVNZ). A
    VEX encoding of a listed legacy SSE move or logic instruction (`vmovups`, `vmovaps`, `vxorps`)
    counts as that instruction: Intel lists MOVUPS, MOVAPS and XORPS but not their VEX forms,
    which perform the same operation in another encoding. A floating-point-domain bit move or
    logic instruction counts as its integer twin (`_X86_FP_TWIN`)."""
    op = op.lower()
    m = re.fullmatch(r"(cmov|set)([a-z]+?)([wlq]?)", op)
    if m and m.group(2) in _X86_CC:
        return (m.group(1) + _X86_CC[m.group(2)]).upper()
    if re.fullmatch(r"movz[bw][wlq]", op):
        return "MOVZX"
    if re.fullmatch(r"movs[bw][wlq]", op):
        return "MOVSX"
    special = {"movslq": "MOVSXD", "movabsq": "MOV", "cqto": "CQO"}
    if op in special:
        return special[op]
    for cand in (op, op[:-1] if op[-1:] in "bwlq" else None):
        if cand and cand.upper() in X86_DOIT:
            return cand.upper()
    if op.startswith("v") and op[1:].upper() in ("MOVUPS", "MOVAPS", "XORPS", "MOVSS"):
        return op[1:].upper()
    base = op[1:] if op.startswith("v") else op
    twin = _X86_FP_TWIN.get(base.upper())
    if twin:
        return twin if not op.startswith("v") else "V" + twin
    return None


def non_doit(fn: Func, isa: str) -> list:
    """Rule G: data instructions of an x86 function that are not on Intel's DOIT list."""
    if isa != "x86":
        return []
    return [i.text for i in fn.insns if i.op != ":label" and not i.op.startswith(".")
            and not X86_NOT_DATA.fullmatch(i.op) and x86_doit_name(i.op) is None]


# Data results that depend on the flags (on Thumb, every instruction in an IT block: handled by
# the predication rule in step_arm).
ARM_FLAG_READ = {
    "aarch64": re.compile(r"csel|csinc|csinv|csneg|cset|csetm|cinc|cinv|cneg|adcs?|sbcs?|ngcs?|fcsel"),
    "thumb": re.compile(r"adcs?|sbcs?|rrxs?"),
}
ARM_NARROW = re.compile(r"ldr(s?[bh])(\.w)?|ldur(s?[bh])|ldar[bh]|ldapr[bh]|ldrex[bh]|ldr(s?[bh])(eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)(\.w)?")
ARM_EXTRACT = re.compile(r"umov|smov|fmov|mov")
COND = r"(eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le|al)"
ARM_NOWRITE = re.compile(r"(cmp|cmn|tst|teq|ccmp|ccmn|fcmp|fccmp|b|bl|blx|bx|br|blr|ret|cbz|cbnz|tbz|tbnz|tbb|tbh|nop|dmb|dsb|isb|prfm|hint|brk|udf|bkpt|wfi|wfe|sev|svc|cpsi[ed]|msr)(\.[a-z]+|\.w|\.n)?|b\.[a-z]+|b" + COND + r"(\.w|\.n)?|bx" + COND)
ARM_STORE = re.compile(r"(st[a-z0-9]*|push(\.w)?|stm[a-z]*)(\.w)?")
ARM_MULTI_LOAD = re.compile(r"(ldp|ldnp|ldpsw|ldrd|ldm[a-z]*|pop)" + COND + r"?(\.w)?")
ARM_TWO_OP_PLAIN = re.compile(r"(movs?|mvns?|movw|movt|movz|movk|movn|uxt[bh]|sxt[bh]|rev[0-9a-z]*|rbit|clz|negs?|adr|adrp|ldr[a-z]*|ldur[a-z]*|ldar[a-z]*|fmov|umov|smov|dup|ins)" + COND + r"?(\.w|\.n)?")


IT_INVERSE = {"eq": "ne", "ne": "eq", "cs": "cc", "cc": "cs", "hs": "lo", "lo": "hs", "mi": "pl", "pl": "mi",
              "vs": "vc", "vc": "vs", "hi": "ls", "ls": "hi", "ge": "lt", "lt": "ge", "gt": "le", "le": "gt"}


def _step_it_shadow(ins: Insn, taint: set, ctx: dict) -> list:
    """One instruction of a Thumb IT block on public flags. Each condition of the block has its
    own copy of the marks (the path on which the instruction runs), so in `itee eq; moveq r0, #0;
    ldrne r0, [sp]; ldrbne r0, [r0]` the load sees the `ldrne` result, not a stale mark that
    survives only on the `eq` path, where it does not run. The copies merge after the block."""
    conds, shadow = ctx["it_conds"], ctx["it_shadow"]
    c = conds[len(conds) - ctx["it"]]
    ctx["it"] -= 1
    base = re.sub(r"(\.w|\.n)$", "", ins.op)
    bare = re.sub(COND + r"$", "", base)
    if re.match(r"(ldr|str|ldm|stm|push|pop|ldrex|strex)", bare):
        ctx["public_pred_mem"] = ctx.get("public_pred_mem", 0) + 1
    sub = {k: v for k, v in ctx.items() if k in ("isa", "sym", "last_cmp", "bitflags")}
    sub["it"] = 0
    hits = step_arm(Insn(op=bare + ins.op[len(base):], ops=ins.ops, text=ins.text), shadow[c], sub)
    hits = [(h[0], h[1], h[2], ctx.get("it_cmp")) for h in hits]
    for k in ("last_cmp", "bitflags"):
        if k in sub:
            ctx[k] = sub[k]
    if ctx["it"] == 0:
        taint.clear()
        for marks in shadow.values():
            taint |= marks
        del ctx["it_shadow"], ctx["it_conds"]
    return hits


def step_arm(ins: Insn, taint: set, ctx: dict) -> list:
    isa = ctx["isa"]
    op, ops, hits = ins.op, ins.ops, []
    if ctx.get("it", 0) > 0 and "it_shadow" in ctx:
        return _step_it_shadow(ins, taint, ctx)
    predicated = ctx.get("it", 0) > 0
    if predicated:
        ctx["it"] -= 1
    sym = ctx.setdefault("sym", {})
    if re.fullmatch(r"it[te]{0,3}", op):
        ctx["it"] = len(op) - 1
        ctx["it_flags"] = "flags" in taint
        ctx["it_cmp"] = ctx.get("last_cmp")
        cond = ops[0].strip().lower() if ops else ""
        if not ctx["it_flags"] and cond in IT_INVERSE:
            # Public flags: track each condition's path separately (see _step_it_shadow).
            ctx["it_conds"] = [cond] + [cond if ch == "t" else IT_INVERSE[cond] for ch in op[2:]]
            ctx["it_shadow"] = {c: set(taint) for c in ctx["it_conds"]}
        return hits
    base0 = re.sub(r"(\.w|\.n)$", "", op)
    if predicated:
        base0 = re.sub(COND + r"$", "", base0)
        if re.match(r"(ldr|str|ldm|stm|push|pop|ldrex|strex)", base0):
            if ctx.get("it_flags"):
                hits.append(("D", ins.text, None, ctx.get("it_cmp")))
            else:
                ctx["public_pred_mem"] = ctx.get("public_pred_mem", 0) + 1
    flags_in = "flags" in taint
    if (re.fullmatch(r"b\.[a-z]+", op) or re.fullmatch(r"b" + COND + r"(\.w|\.n)?", op)) and op not in ("bl", "b.w", "b.n"):
        cond = re.sub(r"^b\.?|(\.w|\.n)$", "", op)
        # Which flag holds the bit: Z after `tst/ands #2^k`, N or C after `lsls #(31-k)`.
        reads = {"Z": ("eq", "ne"), "NC": ("mi", "pl", "cs", "cc", "hs", "lo")}.get(ctx.get("bitflags") or "", ())
        if cond in reads:
            hits.append(("E", ins.text, None, ctx.get("last_cmp")))
        elif flags_in:
            hits.append(("branch", ins.text, None, ctx.get("last_cmp")))
    if re.fullmatch(r"(cbz|cbnz|tbz|tbnz)(\.w|\.n)?", op) and ops and arm_reg(ops[0], isa) in taint:
        k = _imm(ops[1]) if op.startswith("tb") and len(ops) > 2 else None
        hits.append(("E" if k is not None and k >= 1 else "branch", ins.text, None, None))
    if base0 in ("cmp", "cmn", "tst", "teq", "ccmp", "ccmn", "fcmp") or (base0.endswith("s") and base0 not in ("cls", "ins")):
        ctx["last_cmp"] = ins.text
        # One bit (k >= 1) of marked data in the flags: `tst r, #2^k`, `ands r, r, #2^k`, or on
        # Thumb `lsls rd, r, #(31-k)` (bit k to N; `bmi`/`bpl` then test it).
        src = arm_reg(ops[1] if base0 == "ands" and len(ops) > 2 else (ops[0] if ops else ""), isa)
        if base0 in ("lsls",) and len(ops) == 3:
            src, sh = arm_reg(ops[1], isa), _imm(ops[2])
            ctx["bitflags"] = "NC" if src in taint and sh is not None and 1 <= sh <= 30 else None
        elif base0 in ("tst", "ands") and len(ops) >= 2:
            v = _imm(ops[-1])
            ctx["bitflags"] = "Z" if src in taint and v is not None and _single_bit(v & 0xFFFFFFFFFFFFFFFF) else None
        else:
            ctx["bitflags"] = None
    reg_ops = [arm_reg(tok, isa) for o in ops if not o.startswith("[") for tok in re.split(r"[\s,]+", o)]
    t_ops = any(r in taint for r in reg_ops if r)
    if base0 in ("cmp", "cmn", "tst", "teq", "fcmp", "fcmpe") or (isa == "aarch64" and base0 in ("ccmp", "ccmn", "fccmp")):
        reads = predicated or base0 in ("ccmp", "ccmn", "fccmp")
        (taint.add if (t_ops or (reads and flags_in)) else taint.discard)("flags")
        return hits
    if ARM_FLAG_READ[isa].fullmatch(base0) and len(ops) >= 1 and flags_in:
        d = arm_reg(ops[0], isa)
        if d:
            taint.add(d)
            sym.pop(d, None)
            if base0.endswith("s") and base0 not in ("cls",):
                taint.add("flags")
            return hits
    if re.fullmatch(r"(bl|blr|blx)" + COND + r"?(\.w)?", op):
        # Calls clobber the caller-saved registers (AAPCS64: x0-x18, x30; AAPCS: r0-r3, r12, lr).
        clob = [f"x{i}" for i in range(19)] + ["x30"] if isa == "aarch64" else ["r0", "r1", "r2", "r3", "r12", "lr"]
        if not predicated:
            taint.difference_update(clob)
        return hits
    for o in ops:
        regs = arm_mem_regs(o, isa)
        if regs and any(r in taint for r in regs) and not op.startswith("prfm"):
            hits.append(("A", ins.text, next((sym[r] for r in regs if r in sym), None),
                         ctx.get("it_cmp") if predicated else None))
    if not ops or ARM_NOWRITE.fullmatch(op) or ARM_STORE.fullmatch(op):
        return hits
    if ARM_MULTI_LOAD.fullmatch(op):
        for o in ops:
            if o.startswith("["):
                continue
            for r in re.findall(r"[xwr]\d+|lr", o):
                rr = arm_reg(r, isa)
                if rr and not predicated:
                    taint.discard(rr)
        return hits
    dst = arm_reg(ops[0], isa)
    if dst is None:
        return hits
    m = re.match(r"([A-Za-z_.$][\w.$]*)(@PAGE)?$", ops[1]) if op == "adrp" and len(ops) > 1 else None  # Mach-O, ELF
    m = m or (re.match(r":lower16:([A-Za-z_.$][\w.$]*)", ops[1]) if base0 == "movw" and len(ops) > 1 else None)
    if m:
        sym[dst] = m.group(1)
    elif not (base0 in ("add", "movt") and dst in sym):
        sym.pop(dst, None)
    srcs = []
    for o in ops[1:]:
        if o.startswith("["):
            continue
        for tok in re.split(r"[\s,]+", o):
            r = arm_reg(tok, isa)
            if r:
                srcs.append(r)
    base_op = re.sub(r"(\.w|\.n)$", "", op)
    if predicated:
        base_op = re.sub(COND + r"$", "", base_op)
    narrow = ARM_NARROW.fullmatch(op) is not None
    if narrow and len(ops) >= 2 and ops[1].startswith("["):
        inner = ops[1].strip().rstrip("!").strip("[]")
        parts = split_operands(inner)
        base = arm_reg(parts[0], isa) if parts else None
        fixed = any("@PAGEOFF" in x or ":lo12:" in x for x in parts[1:]) or (
            base in sym and all(x.strip().startswith("#") for x in parts[1:]) and len(ops) == 2)
        if fixed:
            narrow = False  # a static at a fixed address (see step_x86)
    ext = base_op in ("uxtb", "uxth", "sxtb", "sxth") or (
        base_op in ("and", "ands") and len(ops) >= 3 and ops[-1].replace(" ", "") in ("#255", "#0xff", "#65535", "#0xffff"))
    if isa == "aarch64" and base_op == "ubfx" and len(ops) == 4:
        try:
            ext = int(ops[3].lstrip("#"), 0) <= 16
        except ValueError:
            pass
    extract = isa == "aarch64" and ARM_EXTRACT.fullmatch(base_op) and len(ops) >= 2 and re.match(r"[vsdbhq]\d", ops[1].strip().lower())
    if narrow or ext or extract:
        taint.add(dst)
        if base0 == "ands":
            taint.add("flags")
        return hits
    if re.fullmatch(r"(eor|eors|sub|subs)", base_op) and len(ops) == 3 and arm_reg(ops[1], isa) == dst and arm_reg(ops[2], isa) == dst:
        if not predicated:
            taint.discard(dst)
        return hits
    rmw = (len(ops) == 2 and isa == "thumb" and not ARM_TWO_OP_PLAIN.fullmatch(op)) or base_op in ("movk", "movt", "bfi", "bfxil")
    t = any(r in taint for r in srcs) or ((rmw or predicated) and dst in taint) or (predicated and ctx.get("it_flags"))
    (taint.add if t else taint.discard)(dst)
    if re.fullmatch(r"(add|adc|sub|sbc|rsb|and|orr|orn|eor|bic|lsl|lsr|asr|ror|mov|mvn|mul|neg|ngc)s", base0):
        (taint.add if t else taint.discard)("flags")
    if isa == "thumb" and re.match(r"[us]m(ull|lal)", base_op) and len(ops) >= 2:
        d2 = arm_reg(ops[1], isa)
        if d2:
            (taint.add if t else taint.discard)(d2)
    return hits


# Rust functions that never return (panics, failed bounds/unwrap checks, allocation failure): a
# call to one ends its block without a fall-through edge, so a register the panic path clobbers
# does not reach the code that LLVM happens to place after it.
NORETURN = re.compile(r"panicking|panic_(bounds_check|fmt|nounwind|const)|(index|len|order|overflow)_fail\b|"
                      r"unwrap_failed|expect_failed|handle_alloc_error|raw_vec\w*handle_error|process\w*abort")


def _noreturn_call(ins: Insn, isa: str) -> bool:
    if isa == "x86":
        call = ins.op in ("call", "callq")
    else:
        call = re.sub(r"(\.w|\.n)$", "", ins.op) == "bl"
    return call and bool(ins.ops) and NORETURN.search(ins.ops[0]) is not None


def _branch(ins: Insn, isa: str, predicated: bool):
    """(is_terminator, falls_through, local target or None, unknown targets) for one instruction."""
    op, ops = ins.op, ins.ops
    if not predicated and _noreturn_call(ins, isa):
        return True, False, None, False
    if isa == "x86":
        if op.startswith("ret") or op == "ud2":
            return True, False, None, False
        if op.startswith("j"):
            tgt = ops[0] if ops else ""
            indirect = tgt.startswith(("*", "%"))
            local = None if indirect or not is_local_label(tgt) else tgt
            cond = op not in ("jmp", "jmpq")
            return True, cond, local, indirect
        return False, True, None, False
    base = re.sub(r"(\.w|\.n)$", "", op)
    if isa == "aarch64":
        if base in ("ret", "br", "brk", "udf"):
            return True, False, None, base == "br"
        if base == "b":
            return True, False, ops[0] if ops and is_local_label(ops[0]) else None, False
        if base.startswith("b.") or base in ("cbz", "cbnz", "tbz", "tbnz"):
            return True, True, ops[-1] if ops and is_local_label(ops[-1]) else None, False
        return False, True, None, False
    # thumb
    if base in ("tbb", "tbh"):
        return True, False, None, True
    if base == "b" or re.fullmatch(r"b" + COND, base):
        cond = base != "b" or predicated
        return True, cond, ops[0] if ops and is_local_label(ops[0]) else None, False
    if base in ("cbz", "cbnz"):
        return True, True, ops[-1] if ops and is_local_label(ops[-1]) else None, False
    if re.fullmatch(r"bx" + COND + "?", base) or (re.fullmatch(r"pop" + COND + "?", base) and any("pc" in o for o in ops)) \
            or (base.startswith("ldr") and ops and ops[0] == "pc") or base in ("udf", "bkpt"):
        return True, predicated, None, False
    return False, True, None, False


def rule_a(fn: Func, isa: str) -> tuple:
    step = step_x86 if isa == "x86" else step_arm
    # Basic blocks: start at labels and after terminators.
    blocks, labels_of = [[]], {}
    it_left = 0
    for ins in fn.insns:
        if ins.op == ":label":
            if blocks[-1]:
                blocks.append([])
            labels_of[ins.ops[0]] = len(blocks) - 1
            continue
        predicated = it_left > 0
        if predicated:
            it_left -= 1
        if isa == "thumb" and re.fullmatch(r"it[te]{0,3}", ins.op):
            it_left = len(ins.op) - 1
        blocks[-1].append(ins)
        term, _, _, _ = _branch(ins, isa, predicated)
        if term and it_left == 0:
            blocks.append([])
    succ = [set() for _ in blocks]
    it_left = 0
    for bi, blk in enumerate(blocks):
        falls = True
        for ins in blk:
            predicated = it_left > 0
            if predicated:
                it_left -= 1
            if isa == "thumb" and re.fullmatch(r"it[te]{0,3}", ins.op):
                it_left = len(ins.op) - 1
            term, ft, tgt, unknown = _branch(ins, isa, predicated)
            if term:
                if tgt in labels_of:
                    succ[bi].add(labels_of[tgt])
                if unknown:
                    succ[bi].update(labels_of.values())
                falls = ft
        if falls and bi + 1 < len(blocks):
            succ[bi].add(bi + 1)
    preds = [set() for _ in blocks]
    for b, ss in enumerate(succ):
        for t in ss:
            preds[t].add(b)
    out = [set() for _ in blocks]
    changed = True
    while changed:
        changed = False
        for bi, blk in enumerate(blocks):
            t = set()
            for p in preds[bi]:
                t |= out[p]
            ctx = {"isa": isa, "it": 0}
            for ins in blk:
                step(ins, t, ctx)
            if t != out[bi]:
                out[bi] = t
                changed = True
    hits, public_pred = [], 0
    for bi, blk in enumerate(blocks):
        t = set()
        for p in preds[bi]:
            t |= out[p]
        ctx = {"isa": isa, "it": 0}
        for ins in blk:
            hits.extend(h + (ins,) for h in step(ins, t, ctx))
        public_pred += ctx.get("public_pred_mem", 0)
    return hits, public_pred


# =============================================================================
# Rules B, C, D
# =============================================================================

def gathers(fn: Func, isa: str):
    if isa != "x86":
        return []
    return [i.text for i in fn.insns if i.op != ":label" and re.fullmatch(r"v?p?gather[a-z0-9]*|vgather[a-z0-9]*|vpgather[a-z0-9]*", i.op)]


def predicated_memory(fn: Func):
    """(predicated loads/stores, predicated data-processing count) in IT blocks."""
    mem, dp, left = [], 0, 0
    for ins in fn.insns:
        if ins.op == ":label":
            continue
        if re.fullmatch(r"it[te]{0,3}", ins.op):
            left = len(ins.op) - 1
            continue
        if left:
            left -= 1
            if re.match(r"(ldr|str|ldm|stm|push|pop|ldrex|strex)", ins.op):
                mem.append(ins.text)
            elif not re.match(r"b", ins.op):
                dp += 1
    return mem, dp


TABLE_SIZES = (256, 512)


@dataclass
class Report:
    rule_a: list = field(default_factory=list)   # (fn, insn)
    rule_b: list = field(default_factory=list)
    rule_c: list = field(default_factory=list)   # (fn, table, size)
    rule_d: list = field(default_factory=list)
    rule_e: list = field(default_factory=list)
    rule_f: list = field(default_factory=list)
    rule_g: list = field(default_factory=list)
    branches: list = field(default_factory=list)  # every other branch on data: measured only
    predicated_dp: int = 0
    public_pred_mem: int = 0
    allowed: dict = field(default_factory=dict)  # (rule, reason) -> uses
    functions: int = 0
    instructions: int = 0


CALL_OPS = {
    "x86": re.compile(r"call[a-z]*|jmp[a-z]*"),
    "aarch64": re.compile(r"bl|b"),
    "thumb": re.compile(r"bl|b(\.w)?"),
}


def callees(fn: Func, isa: str, names: set) -> set:
    """Functions of the same file that `fn` calls or tail-calls directly."""
    out = set()
    for ins in fn.insns:
        if ins.ops and CALL_OPS[isa].fullmatch(ins.op):
            tgt = re.sub(r"@(PLT|GOTPCREL)$", "", ins.ops[0].lstrip("*"))
            if tgt in names:
                out.add(tgt)
    return out


def reachable(funcs: list, isa: str, roots) -> set:
    """Mangled names of every function reachable from those whose demangled name matches `roots`."""
    by_name = {f.name: f for f in funcs}
    names = set(by_name)
    todo = [f.name for f in funcs if re.search(roots, demangle(f.name))]
    seen = set()
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        todo.extend(callees(by_name[n], isa, names) - seen)
    return seen


@dataclass
class Hit:
    """What an allow-list condition sees of a rule A/D finding."""
    table: str | None   # data symbol the address is based on, if known
    cond: str | None    # flag-setting instruction of the enclosing IT block (Thumb), if any
    window: str         # the instruction and the next five, joined with " ; "
    calls: set          # demangled names of every function this function calls


def call_targets(fn: Func, isa: str) -> set:
    out = set()
    for ins in fn.insns:
        if ins.ops and CALL_OPS[isa].fullmatch(ins.op):
            t = re.sub(r"@(PLT|GOTPCREL)(\(%rip\))?$", "", ins.ops[0].lstrip("*"))
            if not is_local_label(t):
                out.add(demangle(t))
    return out


def audit(lines: list, isa: str, scope=None, allow=None, roots=None) -> Report:
    """Run rules A-D.

    `scope(demangled) -> bool` limits the functions audited; `roots` (a regex on the demangled
    name) limits them to the functions reachable from the matching ones. `allow` maps a rule
    letter to a list of (regex on the demangled function name, condition, reason). The condition is
    None (every finding of that rule in the function), a substring of the table symbol or of the
    IT block's flag-setting instruction, or a predicate on a `Hit`. Every use is counted in
    `Report.allowed`, so an exception that stops matching shows up as missing in the report."""
    allow = allow or {}
    rep = Report()

    def allowed(rule, name, hit=None):
        """`hit` is a Hit (rules A, D), a table symbol (rule C) or None (rule B)."""
        for pat, cond, why in allow.get(rule, []):
            if not re.search(pat, name):
                continue
            if cond is None:
                ok = True
            elif callable(cond):
                ok = isinstance(hit, Hit) and bool(cond(hit))
            elif isinstance(hit, Hit):
                ok = any(cond in x for x in (hit.table, hit.cond) if x)
            else:
                ok = hit is not None and cond in hit
            if ok:
                rep.allowed[(rule, why)] = rep.allowed.get((rule, why), 0) + 1
                return True
        return False

    funcs, sizes = parse(lines, isa)
    keep = reachable(funcs, isa, roots) if roots else None
    if roots and not keep:
        raise ValueError(f"no function matches the audit roots {roots!r}")
    for fn in funcs:
        name = demangle(fn.name)
        if scope and not scope(name):
            continue
        if keep is not None and fn.name not in keep:
            continue
        rep.functions += 1
        rep.instructions += sum(1 for i in fn.insns if i.op != ":label")
        hits, public_pred = rule_a(fn, isa)
        rep.public_pred_mem += public_pred
        if hits:
            pos = {id(i): k for k, i in enumerate(fn.insns)}
            body = [i for i in fn.insns if i.op != ":label"]
            bpos = {id(i): k for k, i in enumerate(body)}
            calls = call_targets(fn, isa)
        for rule, text, table, cond, ins in hits:
            k = bpos[id(ins)]
            hit = Hit(table, cond, " ; ".join(i.text for i in body[k:k + 6]), calls)
            if rule != "branch" and allowed(rule, name, hit):
                continue
            extra = ((f"table {table}",) if table else ()) + ((f"condition from: {cond}",) if cond else ())
            {"A": rep.rule_a, "D": rep.rule_d, "E": rep.rule_e, "F": rep.rule_f,
             "branch": rep.branches}[rule].append((name, text) + extra)
        b = gathers(fn, isa)
        if b and not allowed("B", name):
            rep.rule_b.extend((name, t) for t in b)
        for t in non_doit(fn, isa):
            if not allowed("G", name, t):
                rep.rule_g.append((name, t))
        for r in fn.refs:
            sz = sizes.get(r)
            if sz in TABLE_SIZES and not allowed("C", name, r):
                rep.rule_c.append((name, r, sz))
        if isa == "thumb":
            _, dp = predicated_memory(fn)
            rep.predicated_dp += dp
    return rep


def isa_of(target: str) -> str:
    t = target.lower()
    if t.startswith("x86_64") or t.startswith("amd64"):
        return "x86"
    if t.startswith("aarch64") or t.startswith("arm64"):
        return "aarch64"
    if t.startswith("thumb"):
        return "thumb"
    raise ValueError(f"unsupported target {target}")


def print_report(rep: Report, label: str, limit: int = 20) -> bool:
    ok = not (rep.rule_a or rep.rule_b or rep.rule_c or rep.rule_d or rep.rule_e or rep.rule_f or rep.rule_g)
    print(f"[{label}] constant-time rules: {rep.functions} functions, {rep.instructions:,} instructions | "
          f"A (data-dependent address) = {len(rep.rule_a)} | B (gather) = {len(rep.rule_b)} | "
          f"C (256/512-byte table) = {len(rep.rule_c)} | D (predicated load/store) = {len(rep.rule_d)} | "
          f"E (branch on one bit of data) = {len(rep.rule_e)} | "
          f"F (x86 shift by a data-dependent count) = {len(rep.rule_f)} | "
          f"G (x86 instruction not on the DOIT list) = {len(rep.rule_g)} | "
          f"other branches on data (measured, not enforced) = {len(rep.branches)}"
          + (f" | predicated loads/stores on public conditions (allowed) = {rep.public_pred_mem}"
             f" | predicated data-processing (allowed) = {rep.predicated_dp}" if rep.predicated_dp else ""))
    for (rule, why), n in sorted(rep.allowed.items()):
        print(f"  allowed rule {rule} x{n}: {why}")
    for title, items in (("A", rep.rule_a), ("B", rep.rule_b), ("C", rep.rule_c), ("D", rep.rule_d), ("E", rep.rule_e),
                         ("F", rep.rule_f), ("G", rep.rule_g)):
        for it in items[:limit]:
            print(f"  FAIL rule {title}: " + " | ".join(str(x) for x in it), file=sys.stderr)
        if len(items) > limit:
            print(f"  ... {len(items) - limit} more rule {title} findings", file=sys.stderr)
    return ok


# =============================================================================
# Negative self-test
# =============================================================================

def _gf_tables():
    exp, log = [0] * 512, [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        y = x << 1
        if y & 0x100:
            y ^= 0x11B
        x = y ^ x  # multiply by the generator 0x03
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    return exp, log


BAD_CRATE = r'''#![no_std]
#![allow(clippy::all)]
static EXP: [u8; 512] = [{exp}];
static LOG: [u8; 256] = [{log}];
static SBOX: [u8; 256] = [{sbox}];

#[inline(always)]
fn mul_table(a: u8, b: u8) -> u8 {{
    let s = LOG[a as usize] as usize + LOG[b as usize] as usize;
    let p = EXP[s];
    if a == 0 || b == 0 {{ 0 }} else {{ p }}
}}

/// Log/exp multiply over slices: the operands are loaded bytes (rule A must fire).
#[no_mangle]
#[inline(never)]
pub extern "C" fn ct_audit_bad_gf_mul_slices(a: &[u8; 64], b: &[u8; 64], out: &mut [u8; 64]) {{
    for i in 0..64 {{
        out[i] = mul_table(a[i], b[i]);
    }}
}}

/// Log/exp multiply of two byte arguments (rule C must fire; rule A may not see a load).
#[no_mangle]
#[inline(never)]
pub extern "C" fn ct_audit_bad_gf_mul_args(a: u8, b: u8) -> u8 {{
    mul_table(a, b)
}}

/// S-box substitution of a block (rules A and C).
#[no_mangle]
#[inline(never)]
pub extern "C" fn ct_audit_bad_sbox(x: &[u8; 16], out: &mut [u8; 16]) {{
    for i in 0..16 {{
        out[i] = SBOX[x[i] as usize];
    }}
}}

/// Compaction whose store index counts accepted bytes: the index depends on the data only
/// through the flags (`cmp; adc`, `cmp; cinc`, `it lo; addlo`). Rule A must fire.
#[no_mangle]
#[inline(never)]
pub extern "C" fn ct_audit_bad_compact(src: &[u8; 64], out: &mut [u8; 65]) -> usize {{
    let mut f = 0usize;
    for i in 0..64 {{
        out[f] = src[i];
        f += (src[i] < 251) as usize;
    }}
    f
}}

/// A store predicated on a loaded byte: on Cortex-M3 `it lo; strblo` (rule D must fire there).
#[no_mangle]
#[inline(never)]
pub extern "C" fn ct_audit_bad_predicated_store(src: &[u8; 64], out: &mut [u8; 64]) {{
    for i in 0..64 {{
        if src[i] < 251 {{
            out[i] = src[i];
        }}
    }}
}}

extern "C" {{
    fn ct_audit_ext_a(i: usize);
    fn ct_audit_ext_b(i: usize);
}}

/// A branch on bit 2 of a loaded byte (calls in both arms, so it cannot be if-converted): the
/// shape LLVM's select-to-branch optimization gives a masked select. Rule E must fire.
#[no_mangle]
#[inline(never)]
pub extern "C" fn ct_audit_bad_bit_branch(x: &[u8; 16]) {{
    for i in 0..16 {{
        if x[i] & 4 != 0 {{
            unsafe {{ ct_audit_ext_a(i) }}
        }} else {{
            unsafe {{ ct_audit_ext_b(i) }}
        }}
    }}
}}

/// An AVX2 gather (rule B must fire on x86-64).
#[cfg(target_arch = "x86_64")]
#[no_mangle]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn ct_audit_bad_gather(t: *const i32, idx: *const i32, out: *mut i32) {{
    use core::arch::x86_64::*;
    let v = _mm256_loadu_si256(idx as *const __m256i);
    _mm256_storeu_si256(out as *mut __m256i, _mm256_i32gather_epi32::<4>(t, v));
}}

/// A shift by a loaded count (rule F must fire on x86-64).
#[cfg(target_arch = "x86_64")]
#[no_mangle]
#[inline(never)]
pub extern "C" fn ct_audit_bad_var_shift(x: &[u8; 16], v: u64) -> u64 {{
    v >> (x[0] & 63)
}}

/// `leading_zeros` is BSR on baseline x86-64, which is not on Intel's DOIT list (rule G).
#[cfg(target_arch = "x86_64")]
#[no_mangle]
#[inline(never)]
pub extern "C" fn ct_audit_bad_non_doit(x: u64) -> u32 {{
    (x | 1).leading_zeros()
}}

/// A constant-time multiply (shift and xor with masks): no rule may fire.
#[no_mangle]
#[inline(never)]
pub extern "C" fn ct_audit_good_gf_mul_slices(a: &[u8; 64], b: &[u8; 64], out: &mut [u8; 64]) {{
    for i in 0..64 {{
        let (mut x, mut y, mut p) = (a[i], b[i], 0u8);
        for _ in 0..8 {{
            p ^= x & 0u8.wrapping_sub(y & 1);
            x = (x << 1) ^ (0x1Bu8 & 0u8.wrapping_sub(x >> 7));
            y >>= 1;
        }}
        out[i] = p;
    }}
}}
'''


def host_triple() -> str:
    out = subprocess.run(["rustc", "-vV"], capture_output=True, text=True, check=True).stdout
    return next(line.split(":", 1)[1].strip() for line in out.splitlines() if line.startswith("host:"))


def self_test(target: str) -> bool:
    isa = isa_of(target)
    exp, log = _gf_tables()
    sbox = [(i * 167 + 13) % 256 for i in range(256)]  # a bijection, contents irrelevant
    src = BAD_CRATE.format(exp=",".join(map(str, exp)), log=",".join(map(str, log)),
                           sbox=",".join(map(str, sbox)))
    with tempfile.TemporaryDirectory(prefix="ct_audit_selftest_") as d:
        os.makedirs(os.path.join(d, "src"))
        with open(os.path.join(d, "Cargo.toml"), "w") as f:
            f.write('[package]\nname = "ct_audit_bad"\nversion = "0.0.0"\nedition = "2021"\n'
                    '[lib]\npath = "src/lib.rs"\n[profile.release]\nopt-level = 3\npanic = "abort"\n'
                    '[workspace]\n')
        with open(os.path.join(d, "src", "lib.rs"), "w") as f:
            f.write(src)
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = os.path.join(d, "target")
        cmd = ["cargo", "rustc", "--lib", "--release", "--target", target, "--", "--emit=asm"]
        res = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stderr, file=sys.stderr)
            return False
        asm = []
        for root, _, files in os.walk(os.path.join(d, "target")):
            for fn in files:
                if fn.endswith(".s"):
                    asm.append(os.path.join(root, fn))
        with open(max(asm, key=os.path.getsize), encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    rep = audit(lines, isa, scope=lambda n: "ct_audit_" in n)
    fired = {}
    for rule, items in (("A", rep.rule_a), ("B", rep.rule_b), ("C", rep.rule_c), ("D", rep.rule_d), ("E", rep.rule_e),
                        ("F", rep.rule_f), ("G", rep.rule_g)):
        for name, *_ in items:
            fired.setdefault(name.lstrip("_"), set()).add(rule)
    # Required rules per function; an empty set means "at least one rule".
    want = {"ct_audit_bad_gf_mul_slices": {"A"}, "ct_audit_bad_gf_mul_args": set(),
            "ct_audit_bad_sbox": {"A"}, "ct_audit_bad_compact": {"A"}, "ct_audit_bad_bit_branch": {"E"}}
    if isa == "thumb":
        want["ct_audit_bad_predicated_store"] = {"D"}
    if isa == "x86":
        want["ct_audit_bad_gather"] = {"B"}
        want["ct_audit_bad_var_shift"] = {"F"}
        want["ct_audit_bad_non_doit"] = {"G"}
    ok = True
    for fn, must in want.items():
        got = fired.get(fn, set())
        if not got or not must <= got:
            print(f"  self-test FAIL [{target}]: {fn} fired {sorted(got) or 'nothing'}, expected "
                  f"{sorted(must) or 'A or C'}", file=sys.stderr)
            ok = False
        else:
            print(f"  self-test [{target}]: {fn} caught by rule(s) {', '.join(sorted(got))}")
    if "ct_audit_good_gf_mul_slices" in fired:
        print(f"  self-test FAIL [{target}]: the constant-time multiply was flagged: "
              f"{sorted(fired['ct_audit_good_gf_mul_slices'])}", file=sys.stderr)
        ok = False
    else:
        print(f"  self-test [{target}]: constant-time multiply not flagged")
    return ok


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--target", action="append", help="target triple (repeatable)")
    p.add_argument("--asm", help="audit this .s file (with --isa) instead")
    p.add_argument("--isa", choices=("x86", "aarch64", "thumb"))
    p.add_argument("--roots", help="regex: audit only the functions reachable from the matching ones")
    a = p.parse_args()
    if a.self_test:
        targets = a.target or [host_triple()]
        sys.exit(0 if all([self_test(t) for t in targets]) else 1)
    if a.asm and a.isa:
        with open(a.asm, encoding="utf-8", errors="replace") as f:
            r = audit(f.readlines(), a.isa, roots=a.roots)
        sys.exit(0 if print_report(r, a.asm) else 1)
    p.print_help()
