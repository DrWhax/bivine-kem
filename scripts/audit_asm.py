#!/usr/bin/env python3
"""
Automated Constant-Time Division-Free & SIMD Emission Assembly Audit for `bivine-kem`.

Compiles `crates/bivine-kem` with `--emit=asm` in release mode and verifies:
  1. ZERO hardware division instructions (`div`/`idiv` on x86_64, `udiv`/`sdiv` on aarch64)
     across EVERY symbol of the compiled library (all field, linalg, SIMD, XOF, KEM, PKE,
     and DPA/DFA masked routines).
  2. Real SIMD vector instruction emission (NEON on aarch64, AVX2 on x86_64).

Cortex-M3 mode (`--target thumbv7m-none-eabi`, pure `no_std` build) instead verifies that the
variable-latency multiply/divide instructions never touch data:
  - ZERO `udiv`/`sdiv`/`umlal`/`smlal` (UMLAL/UDIV latency is operand-dependent on Cortex-M3),
  - every `umull`/`smull` is an overflow check (`checked_mul` on public parameters): its
    high-result register is compared with #0 by the very next instruction. The GF(2^8) product
    on 32-bit targets is a carry-less multiply from masked 32-bit `MUL`s (constant time).

Every mode then applies the constant-time rules of scripts/ct_audit.py (A: no address computed
from loaded data, B: no gathers, C: no 256/512-byte tables, D: no load/store predicated on data on
Cortex-M3) to every function, with the exceptions in KEM_ALLOW, each of which says why its data is
public, and runs the rules' negative self-test for the same target.

The KEM modes also check that no masked gadget taking a share triple by value (`[Fp; 3]`,
`[u8; 3]`) is called out of line: the ABI would pass the three shares in one register. On
Cortex-M3 a second build with `alloc` (the KEM, HPKE and masked decapsulation need it) gets the
multiply/divide check, rules A-G and this check.

`--f256-kernels` audits the GF(2^8) kernels of analysis/f256_evaluation.md instead (condition 1):
the backends of bench/f256_kernels (every function reachable from the five secret-handling
wrappers keygen/encaps/decaps/solve/fixed-padded, for every backend the target compiles: GFNI and
PSHUFB on x86_64, NEON on aarch64, portable), or with `--target thumbv7m-none-eabi` the Cortex-M3
kernel library bench/f256_kernels/cortex_m3. No exception is allowed there.

Usage:
  python3 scripts/audit_asm.py                       # audit native host target
  python3 scripts/audit_asm.py --target x86_64-unknown-linux-gnu --avx2
  python3 scripts/audit_asm.py --target thumbv7m-none-eabi
  python3 scripts/audit_asm.py --f256-kernels [--target thumbv7m-none-eabi]
"""

import argparse
import glob
import os
import platform
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ct_audit  # noqa: E402


def _min_stack_parse(hit):
    """std::thread::min_stack(), inlined into every function that calls std::thread::scope, reads
    RUST_MIN_STACK with getenv and parses it as a decimal usize: the flagged load is followed by
    `- '0'` and a compare with 9."""
    return any(c.endswith("getenv") for c in hit.calls) and re.search(r"(\$-48|#48)\b.*(\$9|#9)\b", hit.window)


# Exceptions to the constant-time rules for crates/bivine-kem: (regex on the demangled function
# path, condition, reason), see ct_audit.audit. Each one must say why its data is public; a
# finding anywhere else fails the audit, and the report counts every use of every entry.
KEM_ALLOW = {
    "A": [
        (r".", _min_stack_parse,
         "std::thread::min_stack() (inlined via std::thread::scope) parses the RUST_MIN_STACK "
         "environment variable"),
        (r"\b(HpkeError|FaultError|BareMetalError)\b.*::fmt$", None,
         "Display/Debug of an error enum: jump or switch table on the discriminant of an error "
         "the API already returned to the caller"),
        (r"masked::MaskedSecretKeyN::(from_bytes|verify_trapdoor_consistency_masked)$", "switch.table",
         "4-entry switch table indexed by params.id, the public parameter-set id (Freivalds rounds)"),
    ],
    "G": [
        (r".", "cmpxchg",
         "lock cmpxchg on the atomic reference counts and once-flags of std::thread::scope and Arc; "
         "no secret data"),
        (r"masked::MaskRng::oblivious_shuffle$", "bsr",
         "next power of two of the public length (the size of the sorting network)"),
        (r"ct::mode::(enumerated|detect)$", "cpuid",
         "CPUID leaf 7 for USER_DOITM detection: constant inputs, no secret data"),
        (r"ct::mode::(enumerated|detect)$", "xchg",
         "saves rbx (reserved by LLVM) around that CPUID; no secret data"),
    ],
    "C": [
        (r"sha256::compress$", None,
         "SHA-256 round constants K[0..64] (64 x u32 = 256 bytes), read at the public round "
         "index; rule A finds no data-dependent index into them"),
    ],
}


# Masked gadgets that take or return the shares of a secret by value (`[Fp; D]`, `[u8; D]`): an
# out-of-line call would pass them in one register (s0 | s1 << 8 | s2 << 16 ...), so all shares of
# a secret meet in one value. They are #[inline(always)]; this check keeps it so.
SHARE_GADGETS = re.compile(r"(isw_refresh_fp|isw_mul_ref|isw_pow2k|isw_inv_and_nz|isw_dot_ref|isw_combine|share_bit|"
                           r"sec_mux_bytes|sec_mux_32|refresh_u8|neq_bit|lift_fp|one_minus|get_sh|masked_diff_u8)")


def check_share_counts(lines, label):
    """Fail unless the build contains the masked decapsulation for 3 and for 5 shares (generic
    code is only compiled where it is instantiated; `masked::SHARE_COUNT_INSTANCES` pins D = 5)."""
    for d in (3, 5):
        if not any(f"decaps_masked_dfa_innerKj{d}_" in l for l in lines):
            print(f"FAIL: [{label}] decaps_masked_dfa_inner for {d} shares not found (audit scope lost)", file=sys.stderr)
            sys.exit(1)
    print(f"[{label}] SHARE COUNTS PRESENT (masked decapsulation for 3 and 5 shares)")


def share_triple_calls(lines, label):
    """Fail if any call targets a share-triple gadget (it must stay inlined)."""
    bad = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("bl", "call", "callq", "blx", "b", "jmp") and SHARE_GADGETS.search(parts[-1]):
            bad.append(line.strip())
    if bad:
        print(f"FAIL: [{label}] out-of-line calls to share-triple gadgets (shares would be packed in one register):",
              file=sys.stderr)
        for b in bad[:20]:
            print(f"  {b}", file=sys.stderr)
        sys.exit(1)
    print(f"[{label}] SHARE-TRIPLE CHECK PASSED (no out-of-line call to a gadget taking shares by value)")


def ct_rules(lines, isa, label, allow, roots=None):
    """Apply rules A-G (F and G are x86 only); exit 1 on a finding."""
    rep = ct_audit.audit(lines, isa, allow=allow, roots=roots)
    if not ct_audit.print_report(rep, label):
        print(f"FAIL: [{label}] constant-time rule violations (see scripts/ct_audit.py)", file=sys.stderr)
        sys.exit(1)
    return rep


def ct_self_test(target):
    """The rules must still catch a log/exp multiply, an S-box, a flag-indexed compaction, ...
    compiled for this very target (a parser that sees nothing would otherwise pass)."""
    if not ct_audit.self_test(target):
        print(f"FAIL: constant-time rules self-test on {target}", file=sys.stderr)
        sys.exit(1)


def audit_target(repo_root: str, target: str | None, avx2: bool):
    crate_dir = os.path.join(repo_root, "crates", "bivine-kem")
    arch = target.split("-")[0] if target else platform.machine().lower()
    is_x86 = arch in ("x86_64", "amd64")
    is_arm64 = arch in ("aarch64", "arm64")
    if arch.startswith("thumbv7m"):
        return audit_cortex_m3(crate_dir, target)
    if not (is_x86 or is_arm64):
        print(f"Unsupported audit architecture: {arch}", file=sys.stderr)
        sys.exit(1)

    with tempfile.TemporaryDirectory(prefix="bivine_asm_audit_") as tmp_target:
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = tmp_target
        if avx2 and is_x86:
            env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-feature=+avx2").strip()

        cmd = ["cargo", "rustc", "--lib", "--release"]
        if target:
            cmd.extend(["--target", target])
        cmd.extend(["--", "--emit=asm"])

        print(f"Running: {' '.join(cmd)}" + (" (with +avx2)" if (avx2 and is_x86) else ""))
        res = subprocess.run(cmd, cwd=crate_dir, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
            sys.exit(res.returncode)

        asm_files = glob.glob(os.path.join(tmp_target, "**", "*.s"), recursive=True)
        if not asm_files:
            print("ERROR: No emitted .s assembly file found!", file=sys.stderr)
            sys.exit(1)

        asm_path = max(asm_files, key=os.path.getsize)
        with open(asm_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()

        div_re = re.compile(r"i?div[bwlq]?" if is_x86 else r"[us]div")
        cur_fn = "<unknown>"
        divs = []
        simd_ops = 0

        for line in lines:
            stripped = line.strip()
            if line.endswith(":\n") and not line.startswith(".") and not line.startswith("\t") and not line.startswith(" "):
                cur_fn = line[:-2]
                continue
            if not stripped or stripped.startswith(".") or stripped.startswith(";") or stripped.startswith("//") or stripped.startswith("#"):
                continue
            op = stripped.split()[0]
            if not is_x86:
                op = op.split(".")[0]  # Apple syntax: `tbl.16b`, `pmull2.8h`
            if div_re.fullmatch(op):
                divs.append((cur_fn, stripped))
            if is_x86:
                if op.startswith(("vp", "vgf2p8", "gf2p8")) or op in ("vmovdqu", "vmovdqa", "vextracti128", "vinserti128"):
                    simd_ops += 1
            else:
                if op in ("tbl", "pmull", "pmull2", "eor3", "rax1", "xar", "bcax", "umull", "umull2", "ushr", "cmeq", "bsl", "bif", "bit"):
                    simd_ops += 1

        label = f"{target or arch}" + (" (+avx2)" if (avx2 and is_x86) else "")
        print(f"[{label}] Emitted {len(lines):,} ASM lines | div/idiv/udiv/sdiv = {len(divs)} | SIMD vector ops = {simd_ops:,}")
        if divs:
            print("FAIL: Hardware division instructions found:", file=sys.stderr)
            for fn, ins in divs[:25]:
                print(f"  {fn}: {ins}", file=sys.stderr)
            sys.exit(1)
        if simd_ops == 0:
            print("FAIL: Expected SIMD vector instructions to be emitted, found 0!", file=sys.stderr)
            sys.exit(1)
        print(f"[{label}] ASM AUDIT PASSED (0 hardware divisions, {simd_ops:,} SIMD ops verified)!")
    check_share_counts(lines, label)
    share_triple_calls(lines, label)
    ct_rules(lines, "x86" if is_x86 else "aarch64", label, KEM_ALLOW)
    ct_self_test(target or ct_audit.host_triple())
    print(f"[{label}] CONSTANT-TIME RULES PASSED (A-G, with the exceptions listed above)")


def is_overflow_check(insns, i, fn, hi, window=4):
    """True if the high word `hi` of the long multiply at `insns[i]` is compared with #0 (`cmp` or
    `cbz`/`cbnz`) within
    `window` following instructions of the same function, with no intervening write to `hi`
    and no branch (the code shape of `checked_mul`; the scheduler may interleave unrelated ops)."""
    if not hi:
        return False
    for fn2, op, ops, _ in insns[i + 1:i + 1 + window]:
        if fn2 != fn:
            return False
        if re.fullmatch(r"cmp(?:\.w)?", op):
            if ops[:2] == [hi, "#0"]:
                return True
            continue
        if op in ("cbnz", "cbz") and ops and ops[0] == hi:
            return True  # compare-and-branch on the high word: the same check in one instruction
        if op.startswith("b") or op.startswith("it") or (ops and ops[0] == hi):
            return False
    return False


def audit_cortex_m3(crate_dir: str, target: str):
    with tempfile.TemporaryDirectory(prefix="bivine_asm_audit_") as tmp_target:
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = tmp_target
        cmd = ["cargo", "rustc", "--lib", "--release", "--no-default-features", "--target", target,
               "--", "--emit=asm"]
        print(f"Running: {' '.join(cmd)}")
        res = subprocess.run(cmd, cwd=crate_dir, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
            sys.exit(res.returncode)
        asm_files = glob.glob(os.path.join(tmp_target, "**", "*.s"), recursive=True)
        if not asm_files:
            print("ERROR: No emitted .s assembly file found!", file=sys.stderr)
            sys.exit(1)
        with open(max(asm_files, key=os.path.getsize), "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()

    checked, fns_with_insns = m3_multiply_check(lines, target)
    if not any("decaps_baremetal" in f for f in fns_with_insns):
        print("FAIL: decaps_baremetal not found in emitted assembly (audit scope lost)", file=sys.stderr)
        sys.exit(1)
    print(f"[{target}] CORTEX-M3 ASM AUDIT PASSED (no udiv/sdiv/umlal/smlal; "
          f"all {checked} umull are public checked_mul overflow checks)!")
    ct_rules(lines, "thumb", target, KEM_ALLOW)
    ct_self_test(target)
    print(f"[{target}] CONSTANT-TIME RULES PASSED (A-G, with the exceptions listed above)")
    audit_cortex_m3_alloc(crate_dir, target)


def m3_multiply_check(lines, label):
    """Fail on udiv/sdiv/umlal/smlal and on any long multiply that is not an overflow check."""
    insns = []  # (function, op, operands, text)
    cur_fn = "<unknown>"
    for line in lines:
        if line.endswith(":\n") and line[0] not in ".\t ":
            cur_fn = line[:-2]
            continue
        stripped = line.strip()
        if not stripped or stripped[0] in ".@;/#":
            continue
        parts = stripped.split(None, 1)
        operands = [o.strip() for o in parts[1].split(",")] if len(parts) > 1 else []
        insns.append((cur_fn, parts[0], operands, stripped))

    banned_re = re.compile(r"(?:[us]div|[us]mlal)s?(?:\.w)?")
    long_mul_re = re.compile(r"[us]mulls?(?:\.w)?")
    bad = []
    checked = 0
    fns_with_insns = set()
    for i, (fn, op, ops, text) in enumerate(insns):
        fns_with_insns.add(fn)
        if banned_re.fullmatch(op):
            bad.append((fn, text, "variable-latency instruction"))
        elif long_mul_re.fullmatch(op):
            if is_overflow_check(insns, i, fn, ops[1] if len(ops) >= 2 else None):
                checked += 1
            else:
                bad.append((fn, text, "long multiply not used as an overflow check"))

    print(f"[{label}] {len(fns_with_insns)} functions, {len(insns):,} instructions | "
          f"udiv/sdiv/umlal/smlal + data long-multiplies = {len(bad)} | "
          f"checked_mul overflow checks = {checked}")
    if bad:
        print("FAIL: variable-latency multiply/divide on Cortex-M3:", file=sys.stderr)
        for fn, text, why in bad[:25]:
            print(f"  {fn}: {text}  ({why})", file=sys.stderr)
        sys.exit(1)
    return checked, fns_with_insns


def audit_cortex_m3_alloc(crate_dir: str, target: str):
    """The masked decapsulation, the KEM and HPKE need `alloc`, so the pure no_std build has none
    of them. A second build with `alloc` gets the same multiply/divide check, rules A-G and the
    share-triple check."""
    with tempfile.TemporaryDirectory(prefix="bivine_asm_audit_m3a_") as tmp_target:
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = tmp_target
        cmd = ["cargo", "rustc", "--lib", "--release", "--no-default-features", "--features", "alloc",
               "--target", target, "--", "--emit=asm"]
        print(f"Running: {' '.join(cmd)}")
        res = subprocess.run(cmd, cwd=crate_dir, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
            sys.exit(res.returncode)
        asm_files = glob.glob(os.path.join(tmp_target, "**", "*.s"), recursive=True)
        with open(max(asm_files, key=os.path.getsize), "r", encoding="utf-8", errors="replace") as f:
            alines = f.readlines()
        check_share_counts(alines, f"{target} +alloc")
        label = f"{target} +alloc"
        checked, _ = m3_multiply_check(alines, label)
        print(f"[{label}] CORTEX-M3 MULTIPLY/DIVIDE CHECK PASSED (all {checked} umull are overflow checks)")
        ct_rules(alines, "thumb", label, KEM_ALLOW)
        print(f"[{label}] CONSTANT-TIME RULES PASSED (A-G, with the exceptions listed above)")
        share_triple_calls(alines, label)


def emit_asm(crate_dir, cargo_args, cross):
    """`cargo rustc <args> -- --emit=asm` in a fresh target dir; the lines of the largest .s file.
    A binary is still linked; when cross-compiling only that link may fail (the .s comes first)."""
    with tempfile.TemporaryDirectory(prefix="bivine_asm_audit_") as tmp_target:
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = tmp_target
        cmd = ["cargo", "rustc", *cargo_args, "--", "--emit=asm"]
        print(f"Running: {' '.join(cmd)}  (in {os.path.relpath(crate_dir)})")
        res = subprocess.run(cmd, cwd=crate_dir, env=env, capture_output=True, text=True)
        asm_files = glob.glob(os.path.join(tmp_target, "**", "*.s"), recursive=True)
        if res.returncode != 0 and not (cross and asm_files and "linking with" in res.stderr):
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
            sys.exit(res.returncode or 1)
        if not asm_files:
            print("ERROR: No emitted .s assembly file found!", file=sys.stderr)
            sys.exit(1)
        with open(max(asm_files, key=os.path.getsize), "r", encoding="utf-8", errors="replace") as f:
            return f.readlines()


# The functions of bench/f256_kernels that handle secrets: the wrappers of gf_impl! in e2e.rs
# (#[inline(never)] for this audit), one per backend; everything they call is audited with them.
F256_ROOTS = r"e2e::gf_impls::(kg|en|de|so|fx)$"


def audit_f256_kernels(repo_root, target):
    bench = os.path.join(repo_root, "bench", "f256_kernels")
    if target and target.startswith("thumbv7m"):
        lines = emit_asm(os.path.join(bench, "cortex_m3"), ["--lib", "--release", "--target", target], cross=True)
        label = f"f256_cm3 {target}"
        rep = ct_rules(lines, "thumb", label, allow={})
        funcs, _ = ct_audit.parse(lines, "thumb")
        names = {ct_audit.demangle(f.name) for f in funcs}
        need = ["gf256::mul", "gf256::axpy_swar", "gf256::dot_swar16", "gf256::dot_bitsliced", "f251::row_elim"]
        missing = [n for n in need if not any(x.endswith(n) for x in names)]
    else:
        host = ct_audit.host_triple()
        args = ["--release", "--bin", "f256_kernels", "--config", "profile.release.lto=false"]
        if target:
            args += ["--target", target]
        lines = emit_asm(bench, args, cross=bool(target) and target != host)
        isa = ct_audit.isa_of(target or host)
        label = f"f256_kernels {target or host}"
        rep = ct_rules(lines, isa, label, allow={}, roots=F256_ROOTS)
        funcs, _ = ct_audit.parse(lines, isa)
        names = {ct_audit.demangle(f.name).rsplit("::", 1)[-1] for f in funcs
                 if re.search(F256_ROOTS, ct_audit.demangle(f.name))}
        missing = sorted({"kg", "en", "de", "so", "fx"} - names)
    if missing:
        print(f"FAIL: [{label}] audit scope lost, not in the assembly: {missing}", file=sys.stderr)
        sys.exit(1)
    ct_self_test(target or ct_audit.host_triple())
    print(f"[{label}] F256 KERNEL CONSTANT-TIME AUDIT PASSED ({rep.functions} functions, "
          f"{rep.instructions:,} instructions, rules A-G, no exceptions)")


def main():
    parser = argparse.ArgumentParser(description="Audit bivine-kem emitted assembly for 0 divisions & SIMD emission.")
    parser.add_argument("--target", default=None, help="Optional Rust target triple (e.g. x86_64-unknown-linux-gnu)")
    parser.add_argument("--avx2", action="store_true", help="Enable -C target-feature=+avx2 on x86_64")
    parser.add_argument("--f256-kernels", action="store_true",
                        help="audit the GF(2^8) kernels in bench/f256_kernels (constant-time rules only)")
    args = parser.parse_args()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if args.f256_kernels:
        audit_f256_kernels(repo_root, args.target)
    else:
        audit_target(repo_root, args.target, args.avx2)


if __name__ == "__main__":
    main()
