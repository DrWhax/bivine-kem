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
    high-result register is compared with #0 by the very next instruction. Field and mod-250
    reductions on 32-bit targets use the 32-bit-only fold16 path (constant-time `MUL`).

Usage:
  python3 scripts/audit_asm.py                       # audit native host target
  python3 scripts/audit_asm.py --target x86_64-unknown-linux-gnu --avx2
  python3 scripts/audit_asm.py --target thumbv7m-none-eabi
"""

import argparse
import glob
import os
import platform
import re
import subprocess
import sys
import tempfile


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
            if div_re.fullmatch(op):
                divs.append((cur_fn, stripped))
            if is_x86:
                if op.startswith("vp") or op in ("vmovdqu", "vmovdqa", "vpermq", "vextracti128", "vinserti128"):
                    simd_ops += 1
            else:
                if op in ("umull", "umlal", "umull2", "umlal2", "uqsub", "eor3", "rax1", "xar", "bcax", "addv", "cmhs", "ushr", "mla", "mls"):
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


def is_overflow_check(insns, i, fn, hi, window=4):
    """True if the high word `hi` of the long multiply at `insns[i]` is compared with #0 within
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

    print(f"[{target}] {len(fns_with_insns)} functions, {len(insns):,} instructions | "
          f"udiv/sdiv/umlal/smlal + data long-multiplies = {len(bad)} | "
          f"checked_mul overflow checks = {checked}")
    if bad:
        print("FAIL: variable-latency multiply/divide on Cortex-M3:", file=sys.stderr)
        for fn, text, why in bad[:25]:
            print(f"  {fn}: {text}  ({why})", file=sys.stderr)
        sys.exit(1)
    if not any("decaps_baremetal" in f for f in fns_with_insns):
        print("FAIL: decaps_baremetal not found in emitted assembly (audit scope lost)", file=sys.stderr)
        sys.exit(1)
    print(f"[{target}] CORTEX-M3 ASM AUDIT PASSED (no udiv/sdiv/umlal/smlal; "
          f"all {checked} umull are public checked_mul overflow checks)!")


def main():
    parser = argparse.ArgumentParser(description="Audit bivine-kem emitted assembly for 0 divisions & SIMD emission.")
    parser.add_argument("--target", default=None, help="Optional Rust target triple (e.g. x86_64-unknown-linux-gnu)")
    parser.add_argument("--avx2", action="store_true", help="Enable -C target-feature=+avx2 on x86_64")
    args = parser.parse_args()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    audit_target(repo_root, args.target, args.avx2)


if __name__ == "__main__":
    main()
