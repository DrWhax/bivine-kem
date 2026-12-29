#!/usr/bin/env python3
"""Static Cortex-M3 cycle estimate for the F_251 and GF(2^8) kernels in cortex_m3/.

THIS IS A STATIC ESTIMATE FROM THE INSTRUCTION LISTING, NOT A MEASUREMENT. No Cortex-M3
hardware or cycle-accurate simulator was used.

What it does:
  1. Builds cortex_m3/ with `cargo rustc --release --target thumbv7m-none-eabi -- --emit=asm`
     (or reads an existing listing given with --asm).
  2. For each kernel, finds the hot loop: the innermost loop (a backward branch to an earlier
     label) that loads the most field data per iteration. Data loads are loads not addressed
     through sp or the frame pointer r7; their widths give the elements per iteration, which
     also detects loop unrolling.
  3. Applies the Cortex-M3 instruction timings of the Technical Reference Manual (ARM DDI 0337,
     "Instruction set summary" / processor instruction timings table) and reports cycles per
     loop iteration and per element, as a [best, worst] range:
       - data processing, shifts, bit-field, extend, compare, MOV/MOVW/MOVT, MUL: 1 cycle
       - MLA, MLS: 2; UMULL/SMULL: 3-5; UMLAL/SMLAL: 4-7; UDIV/SDIV: 2-12 (data-dependent:
         flagged, the kernels must not contain them)
       - LDR/LDRB/LDRH/STR/STRB/STRH (single): 2. "Neighboring load and store single
         instructions can pipeline their address and data phases": in the best case a single
         load/store right after another one costs 1.
       - LDRD/STRD: 1+2; LDM/STM/PUSH/POP: 1+N (N registers; +P when POP loads pc)
       - B, BL, BX, BLX and taken conditional branches / CBZ / CBNZ: 1+P with P = 1..3
         (pipeline refill); untaken conditional branch: 1. The loop-closing branch is taken.
       - IT: 0-1 (can be folded into the preceding instruction).
     Not modelled: flash wait states (zero-wait-state memory assumed), bus contention,
     interrupts. Loop-carried overhead (pointer updates, compare, branch) is included because
     it is in the loop body.
  4. Prints the instruction mix of each hot loop and a summary table F_251 vs GF(2^8).

Usage:
  python3 bench/f256_kernels/cm3_cycles.py                # build and analyse
  python3 bench/f256_kernels/cm3_cycles.py --asm FILE.s   # analyse an existing listing
  python3 bench/f256_kernels/cm3_cycles.py --show gf256::axpy_swar   # annotated hot loop
  python3 bench/f256_kernels/cm3_cycles.py --markdown     # summary as a Markdown table
"""

import argparse
import glob
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CRATE = os.path.join(HERE, "cortex_m3")
TARGET = "thumbv7m-none-eabi"

# (module, function, kind, bytes of field data loaded per element, operation, description)
#   kind "call":   straight-line function, cycles per call (excluding the return)
#   kind "loop":   cycles per element of the hot loop, plus per-call overhead
#   kind "public": like "loop", but the loop branches on public data; the estimate assumes
#                  the fall-through path at every forward branch (the common case)
#   kind "rounds": fixed 24-round loop; "bytes" = data loaded per round (the round constant)
KERNELS = [
    ("f251", "mul", "call", 0, "mul", "Fp::mul_const: MUL + fold16 + 2 csub"),
    ("gf256", "mul", "call", 0, "mul", "clmul (mask/AND/EOR per bit) + 2-fold reduction"),
    ("f251", "dot", "loop", 2, "dot", "dot_fp_scalar: MUL, u64 accumulate, 1 reduction"),
    ("gf256", "dot_clmul", "loop", 2, "dot", "1 element/iter, unreduced XOR, 1 reduction"),
    ("gf256", "dot_swar16", "loop", 2, "dot", "SWAR, 2 x 16-bit lanes, 4 elements/word pair"),
    ("gf256", "dot_bitsliced", "loop", 2, "dot",
     "bit-sliced, 32 elements/iter, Karatsuba 3 x (4x4)"),
    ("f251", "axpy_u32", "loop", 5, "axpy", "axpy_u32_scalar: u32 accumulators (lazy)"),
    ("gf256", "axpy_swar", "loop", 2, "axpy", "SWAR, 4 bytes/word, 8 constants c*x^i"),
    ("f251", "row_elim", "loop", 2, "row_elim", "ct_row_elim_scalar: mul + sub per element"),
    ("f251", "reduce_u32", "loop", 4, "reduce", "fold16 per accumulator (once per sum)"),
    ("f251", "reject_public", "public", 1, "reject",
     "squeeze_fp_public inner loop, per input byte"),
    ("sponge", "permute", "rounds", 8, "keccak", "Keccak-f[1600] of src/keccak.rs"),
]
ROUNDS = 24
SHAKE128_RATE = 168

CONDS = "eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le|al"
COND_BRANCH = re.compile(rf"^b({CONDS})$")
ALU_OPS = {
    "mov", "mvn", "movw", "movt", "add", "addw", "adc", "sub", "subw", "sbc", "rsb", "neg",
    "and", "orr", "orn", "eor", "bic", "lsl", "lsr", "asr", "ror", "rrx", "cmp", "cmn", "tst",
    "teq", "ubfx", "sbfx", "bfi", "bfc", "uxtb", "uxth", "sxtb", "sxth", "rev", "rev16",
    "revsh", "rbit", "clz", "adr", "ssat", "usat", "nop",
}
MUL1 = {"mul"}
MUL2 = {"mla", "mls"}
LONGMUL = {"umull": (3, 5), "smull": (3, 5), "umlal": (4, 7), "smlal": (4, 7)}
DIV = {"udiv": (2, 12), "sdiv": (2, 12)}
LOAD_W = {"ldr": 4, "ldrb": 1, "ldrsb": 1, "ldrh": 2, "ldrsh": 2, "ldrd": 8}
STORES = {"str", "strb", "strh", "strd"}
MULTI_LOAD = re.compile(r"^(ldm(ia|db|fd|ea)?|pop)$")
MULTI_STORE = re.compile(r"^(stm(ia|db|fd|ea)?|push)$")
KNOWN = sorted(ALU_OPS | MUL1 | MUL2 | set(LONGMUL) | set(DIV) | set(LOAD_W) | STORES,
               key=len, reverse=True)
P_MIN, P_MAX = 1, 3


def normalize(mnemonic):
    """Return (base op, condition or None) for a UAL mnemonic such as `eormi.w` or `adds`."""
    m = mnemonic.lower().split(".")[0]
    if m in ("b", "bl", "bx", "blx", "cbz", "cbnz", "tbb", "tbh"):
        return m, None
    cm = COND_BRANCH.match(m)
    if cm:
        return "b", cm.group(1)
    if re.fullmatch(r"it[te]{0,3}", m):
        return "it", None
    if MULTI_LOAD.match(m) or MULTI_STORE.match(m):
        return m, None
    for op in KNOWN:
        if m.startswith(op):
            rest = m[len(op):]
            if rest in ("", "s"):
                return op, None
            for pre in ("", "s"):
                if rest.startswith(pre) and re.fullmatch(CONDS, rest[len(pre):] or "x"):
                    return op, rest[len(pre):]
    return m, None


def reg_count(operands):
    m = re.search(r"\{([^}]*)\}", operands)
    if not m:
        return 1
    n = 0
    for part in m.group(1).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            n += int(b.strip()[1:]) - int(a.strip()[1:]) + 1
        elif part:
            n += 1
    return n


class Insn:
    def __init__(self, text):
        self.text = text
        parts = text.split(None, 1)
        self.mnemonic = parts[0]
        self.operands = parts[1] if len(parts) > 1 else ""
        self.op, self.cond = normalize(self.mnemonic)
        self.target = None
        if self.op in ("b", "cbz", "cbnz"):
            self.target = self.operands.split(",")[-1].strip()

    @property
    def is_single_mem(self):
        return self.op in ("ldr", "ldrb", "ldrsb", "ldrh", "ldrsh", "str", "strb", "strh")

    def stack_relative(self, fp_is_r7):
        o = self.operands.replace(" ", "")
        return "[sp" in o or (fp_is_r7 and "[r7" in o)

    def data_bytes(self, fp_is_r7):
        """Bytes of field data loaded (0 for stack, literal-pool and non-load instructions)."""
        if self.op in LOAD_W and "[" in self.operands and not self.stack_relative(fp_is_r7):
            return LOAD_W[self.op]
        if self.op.startswith("ldm") and not self.operands.replace(" ", "").startswith("sp"):
            return 4 * reg_count(self.operands)
        return 0

    def cls(self):
        if self.op in ALU_OPS:
            return "alu+shift" if re.search(r",\s*(lsl|lsr|asr|ror)\s+#", self.operands) else "alu"
        if self.op in MUL1:
            return "mul"
        if self.op in MUL2:
            return "mla/mls"
        if self.op in LONGMUL or self.op in DIV:
            return "VARIABLE-LATENCY"
        if self.op in LOAD_W or MULTI_LOAD.match(self.op):
            return "load"
        if self.op in STORES or MULTI_STORE.match(self.op):
            return "store"
        if self.op in ("b", "bl", "bx", "blx", "cbz", "cbnz", "tbb", "tbh"):
            return "branch"
        if self.op == "it":
            return "it"
        return "UNKNOWN"

    def cycles(self, prev, taken):
        """(best, worst) cycles. `prev` is the previous instruction (for load/store
        pipelining), `taken` whether this branch is taken."""
        op = self.op
        if op in ALU_OPS or op in MUL1:
            return (1, 1)
        if op in MUL2:
            return (2, 2)
        if op in LONGMUL:
            return LONGMUL[op]
        if op in DIV:
            return DIV[op]
        if self.is_single_mem:
            best = 1 if (prev is not None and prev.is_single_mem) else 2
            return (best, 2)
        if op in ("ldrd", "strd"):
            return (3, 3)
        if MULTI_LOAD.match(op) or MULTI_STORE.match(op):
            n = 1 + reg_count(self.operands)
            if op == "pop" and "pc" in self.operands:
                return (n + P_MIN, n + P_MAX)
            return (n, n)
        if op in ("b", "cbz", "cbnz"):
            if self.cond is None and op == "b":
                return (1 + P_MIN, 1 + P_MAX)
            return (1 + P_MIN, 1 + P_MAX) if taken else (1, 1)
        if op in ("bl", "bx", "blx"):
            return (1 + P_MIN, 1 + P_MAX)
        if op in ("tbb", "tbh"):
            return (2 + P_MIN, 2 + P_MAX)
        if op == "it":
            return (0, 1)
        return (1, 1)


def parse_functions(path):
    """Return {symbol: [("label", name) | ("insn", Insn)]}."""
    funcs = {}
    cur = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            if line[0] not in " \t":
                if line.endswith(":"):
                    name = line[:-1]
                    if name.startswith("."):
                        if cur is not None:
                            funcs[cur].append(("label", name))
                    else:
                        cur = name
                        funcs[cur] = []
                continue
            s = line.strip()
            if s[0] in ".@/;#":
                continue
            s = s.split("@")[0].strip()
            if cur is not None and s:
                funcs[cur].append(("insn", Insn(s)))
    return funcs


def find_symbol(funcs, module, name):
    pat = re.compile(rf"8f256_cm3{len(module)}{module}{len(name)}{name}(17h[0-9a-f]{{16}}E)?$")
    hits = [s for s in funcs if pat.search(s)]
    if len(hits) != 1:
        raise SystemExit(f"cannot find a unique symbol for {module}::{name} (found {hits})")
    return hits[0]


def analyse(items):
    insns = [(i, it[1]) for i, it in enumerate(items) if it[0] == "insn"]
    labels = {it[1]: i for i, it in enumerate(items) if it[0] == "label"}
    fp_is_r7 = any(ins.op == "add" and ins.operands.replace(" ", "").startswith("r7,sp")
                   or ins.op == "mov" and ins.operands.replace(" ", "") == "r7,sp"
                   for _, ins in insns[:8])
    # one loop per header label, closed by its last backward branch (a loop can have several
    # latches, e.g. the accept and reject paths of a rejection sampler)
    last_latch = {}
    for idx, ins in insns:
        if ins.target in labels and labels[ins.target] < idx:
            last_latch[labels[ins.target]] = idx
    loops = sorted(last_latch.items())
    innermost = [l for l in loops
                 if not any(o != l and l[0] <= o[0] and o[1] <= l[1] for o in loops)]
    nested = [l for l in loops if l not in innermost]

    def body(l):
        return [ins for i, ins in insns if l[0] < i <= l[1]]

    def cost(seq, back_idx=None):
        best = worst = 0
        prev = None
        for k, ins in enumerate(seq):
            taken = back_idx is not None and k == back_idx
            b, w = ins.cycles(prev, taken)
            best += b
            worst += w
            prev = ins
        return best, worst

    res = {"fp_is_r7": fp_is_r7, "nested": nested, "loops": []}
    for l in innermost:
        seq = body(l)
        res["loops"].append({
            "range": l,
            "insns": seq,
            "data_bytes": sum(ins.data_bytes(fp_is_r7) for ins in seq),
            "cycles": cost(seq, back_idx=len(seq) - 1),
            "fwd_branches": [ins.text for ins in seq[:-1] if ins.cls() == "branch"],
        })
    in_loop = set()
    for l in loops:
        in_loop.update(i for i, _ in insns if l[0] < i <= l[1])
    # straight-line code outside loops, minus cold panic paths (blocks ending in a call to a
    # panic function, and everything after it up to the next label)
    outside = []
    cold = False
    for i, it in enumerate(items):
        if it[0] == "label":
            cold = False
            continue
        ins = it[1]
        if i in in_loop or cold:
            continue
        if ins.op == "bl" and "panic" in ins.operands:
            cold = True
            continue
        outside.append(ins)
    res["outside"] = outside
    res["outside_cycles"] = cost(outside)
    return res


def mix(seq):
    counts = {}
    for ins in seq:
        counts[ins.cls()] = counts.get(ins.cls(), 0) + 1
    order = ["alu", "alu+shift", "mul", "mla/mls", "load", "store", "branch", "it",
             "VARIABLE-LATENCY", "UNKNOWN"]
    return ", ".join(f"{counts[k]} {k}" for k in order if k in counts)


def build():
    cmd = ["cargo", "rustc", "--release", "--target", TARGET, "--", "--emit=asm"]
    print(f"# {' '.join(cmd)}  (in {os.path.relpath(CRATE)})", file=sys.stderr)
    r = subprocess.run(cmd, cwd=CRATE, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        sys.exit(r.returncode)
    hits = glob.glob(os.path.join(CRATE, "target", TARGET, "release", "**", "f256_cm3-*.s"),
                     recursive=True)
    if not hits:
        raise SystemExit("no f256_cm3-*.s listing found under cortex_m3/target")
    return max(hits, key=os.path.getmtime)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--asm", help="analyse this listing instead of building")
    ap.add_argument("--show", help="print the annotated hot loop of MODULE::FN")
    ap.add_argument("--markdown", action="store_true", help="print the summary as Markdown")
    ap.add_argument("--n", type=int, default=156, help="row length for amortized figures")
    args = ap.parse_args()
    path = args.asm or build()
    funcs = parse_functions(path)

    print("STATIC ESTIMATE from the thumbv7m-none-eabi listing and the Cortex-M3 TRM timings "
          "(ARM DDI 0337), NOT a measurement.")
    print("Ranges are [best, worst]: best = taken branch 1+1, single loads/stores pipelined, "
          "IT folded; worst = 1+3, no pipelining, IT 1 cycle. Zero-wait-state memory assumed.")
    print(f"listing: {os.path.relpath(path)}\n")

    rows = []
    bad = False
    for module, name, kind, bpe, opname, desc in KERNELS:
        sym = find_symbol(funcs, module, name)
        items = funcs[sym]
        a = analyse(items)
        field = {"f251": "F251", "gf256": "GF256"}.get(module, "both")
        label = f"{module}::{name}"
        for ins in (ins for t, ins in items if t == "insn"):
            if ins.cls() in ("VARIABLE-LATENCY", "UNKNOWN"):
                print(f"WARNING {label}: {ins.cls()} instruction `{ins.text}`")
                bad = bad or ins.cls() == "VARIABLE-LATENCY"
        predicated = [ins.text for t, ins in items if t == "insn" and ins.cond
                      and ins.op not in ("b",)]
        if kind == "call":
            seq = [ins for t, ins in items if t == "insn"]
            # drop the return (pop {.., pc} or bx lr) and the frame setup: a real caller inlines
            body = [ins for ins in seq if not (ins.op in ("push", "pop", "bx")
                                               or ins.text.replace(" ", "") == "movr7,sp")]
            best = worst = 0
            prev = None
            for ins in body:
                b, w = ins.cycles(prev, False)
                best, worst, prev = best + b, worst + w, ins
            rows.append(dict(op=opname, field=field, label=label, desc=desc, kind=kind,
                             per=(best, worst), n_insn=len(body), mix=mix(body),
                             predicated=predicated))
            if args.show == label:
                for ins in body:
                    print(f"    {ins.text}")
            continue
        if a["nested"]:
            # the hot loop would contain an inner loop of unknown trip count: refuse to estimate
            print(f"ERROR {label}: nested loops {a['nested']}; the per-element figure would "
                  "be wrong (unroll the inner loop)")
            bad = True
            continue
        loops = [l for l in a["loops"] if l["data_bytes"] > 0]
        if not loops:
            raise SystemExit(f"{label}: no loop with data loads found")
        hot = max(loops, key=lambda l: (l["data_bytes"], len(l["insns"])))
        elems = hot["data_bytes"] / bpe
        if elems != int(elems):
            print(f"WARNING {label}: {hot['data_bytes']} data bytes/iter is not a multiple of "
                  f"{bpe} bytes/element")
        elems = int(elems) or 1
        b, w = hot["cycles"]
        ob, ow = a["outside_cycles"]
        row = dict(op=opname, field=field, label=label, desc=desc, kind=kind, elems=elems,
                   n_insn=len(hot["insns"]), iter=(b, w), per=(b / elems, w / elems),
                   over=(ob, ow), mix=mix(hot["insns"]), predicated=predicated,
                   amort=((b / elems) + ob / args.n, (w / elems) + ow / args.n))
        if kind == "rounds":
            iters = ROUNDS / elems
            row["per"] = (iters * b + ob, iters * w + ow)
        rows.append(row)
        if hot["fwd_branches"] and kind not in ("public",):
            print(f"WARNING {label}: forward branches inside the hot loop: {hot['fwd_branches']}")
        if args.show == label:
            prev = None
            for k, ins in enumerate(hot["insns"]):
                c = ins.cycles(prev, k == len(hot["insns"]) - 1)
                db = ins.data_bytes(a["fp_is_r7"])
                print(f"    {c[0]}-{c[1]}  {ins.text}" + (f"    ; data {db} B" if db else ""))
                prev = ins

    print("Per-kernel detail (hot loop = innermost loop with the most data loads per iteration)")
    for r in rows:
        print(f"  {r['label']:<20} {r['desc']}")
        if r["kind"] == "call":
            print(f"      per call: {r['n_insn']} instructions, {r['per'][0]}-{r['per'][1]} "
                  f"cycles  [{r['mix']}]")
        elif r["kind"] == "rounds":
            print(f"      round loop: {r['elems']} round(s)/iter, {r['n_insn']} instructions, "
                  f"{r['iter'][0]}-{r['iter'][1]} cycles/iter  [{r['mix']}]\n"
                  f"      per permutation: {r['per'][0]:.0f}-{r['per'][1]:.0f} cycles = "
                  f"{r['per'][0] / SHAKE128_RATE:.0f}-{r['per'][1] / SHAKE128_RATE:.0f} "
                  f"cycles per SHAKE128 output byte")
        else:
            note = " (fall-through path at every public branch)" if r["kind"] == "public" else ""
            print(f"      hot loop: {r['elems']} elements/iter, {r['n_insn']} instructions, "
                  f"{r['iter'][0]}-{r['iter'][1]} cycles/iter -> "
                  f"{r['per'][0]:.2f}-{r['per'][1]:.2f} cycles/element{note}  [{r['mix']}]\n"
                  f"      outside loops (setup, tail, final reduction; upper bound): "
                  f"{r['over'][0]}-{r['over'][1]} cycles per call")
        if r["predicated"]:
            print(f"      predicated (IT block) instructions: {len(r['predicated'])}, e.g. "
                  f"`{r['predicated'][0]}`")

    by = {r["label"]: r for r in rows}
    print(f"\nSummary: F251 vs GF256 on Cortex-M3 (STATIC ESTIMATE; cycles per element; "
          f"amortized = hot loop + outside-loop cycles / n, n = {args.n})")
    ops = [("mul", "single multiplication (cycles per call)"),
           ("dot", "dot product, variable x variable"),
           ("axpy", "scalar x vector accumulate (sum r_i M_i inner loop)"),
           ("row_elim", "Gauss-Jordan row elimination (GF256: same kernel as axpy)"),
           ("reduce", "final reduction of lazy accumulators (F251 only, once per sum)"),
           ("reject", "public rejection sampling loop (F251 only), per input byte")]
    lines = []
    if args.markdown:
        lines.append("| Operation | Field | Kernel | Hot loop, cycles/element | "
                     f"Amortized at n = {args.n} | Instruction mix of the hot loop |")
        lines.append("|---|---|---|---:|---:|---|")
    for op, title in ops:
        sel = [r for r in rows if r["op"] == op]
        if op == "row_elim":
            sel += [dict(r, label=r["label"] + " (same)") for r in rows
                    if r["op"] == "axpy" and r["field"] == "GF256"]
        if not args.markdown:
            print(f"  {title}")
        for r in sel:
            if r["kind"] == "call":
                per = f"{r['per'][0]}-{r['per'][1]}"
                am = per
            else:
                per = f"{r['per'][0]:.1f}-{r['per'][1]:.1f}"
                am = f"{r['amort'][0]:.1f}-{r['amort'][1]:.1f}"
            if args.markdown:
                lines.append(f"| {title} | {r['field']} | `{r['label']}` | {per} | {am} | "
                             f"{r['mix']} |")
            else:
                print(f"    {r['field']:<6} {r['label']:<28} {per:>11}   amortized {am:>11}")
    if args.markdown:
        print("\n".join(lines))

    # Derived projection for the streaming encaps loop (one public element of M_i: SHAKE128
    # output, rejection for F251, one axpy step). Arithmetic on the figures above, not a run.
    if all(k in by for k in ("sponge::permute", "f251::reject_public", "f251::axpy_u32",
                             "gf256::axpy_swar")):
        kb = [c / SHAKE128_RATE for c in by["sponge::permute"]["per"]]
        rj = by["f251::reject_public"]["per"]
        f_ax = by["f251::axpy_u32"]["per"]
        g_ax = by["gf256::axpy_swar"]["per"]
        over = 256 / 251
        f = [kb[i] * over + rj[i] * over + f_ax[i] for i in range(2)]
        g = [kb[i] + g_ax[i] for i in range(2)]
        print("\nDerived (arithmetic on the rows above, not a run): cycles per public matrix "
              "element in streaming encaps = SHAKE128 bytes + rejection (F251) + one axpy step")
        print(f"    F251   {kb[0]:.0f}-{kb[1]:.0f} x 256/251 + {rj[0]:.1f}-{rj[1]:.1f} x 256/251 "
              f"+ {f_ax[0]:.1f}-{f_ax[1]:.1f} = {f[0]:.0f}-{f[1]:.0f}")
        print(f"    GF256  {kb[0]:.0f}-{kb[1]:.0f} + {g_ax[0]:.1f}-{g_ax[1]:.1f} "
              f"= {g[0]:.0f}-{g[1]:.0f}   (GF256/F251 = {g[0] / f[0]:.2f}-{g[1] / f[1]:.2f})")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
