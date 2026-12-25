#!/usr/bin/env python3
"""
Automated Constant-Time Division-Free & SIMD Emission Assembly Audit for `bipov-kem`.

Compiles `crates/bipov-kem` with `--emit=asm` in release mode and verifies:
  1. ZERO hardware division instructions (`div`/`idiv` on x86_64, `udiv`/`sdiv` on aarch64)
     across EVERY symbol of the compiled library (all field, linalg, SIMD, XOF, KEM, PKE,
     and DPA/DFA masked routines).
  2. Real SIMD vector instruction emission (NEON on aarch64, AVX2 on x86_64).

Usage:
  python3 scripts/audit_asm.py                       # audit native host target
  python3 scripts/audit_asm.py --target x86_64-unknown-linux-gnu --avx2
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
    crate_dir = os.path.join(repo_root, "crates", "bipov-kem")
    arch = target.split("-")[0] if target else platform.machine().lower()
    is_x86 = arch in ("x86_64", "amd64")
    is_arm64 = arch in ("aarch64", "arm64")
    if not (is_x86 or is_arm64):
        print(f"Unsupported audit architecture: {arch}", file=sys.stderr)
        sys.exit(1)

    with tempfile.TemporaryDirectory(prefix="bipov_asm_audit_") as tmp_target:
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


def main():
    parser = argparse.ArgumentParser(description="Audit bipov-kem emitted assembly for 0 divisions & SIMD emission.")
    parser.add_argument("--target", default=None, help="Optional Rust target triple (e.g. x86_64-unknown-linux-gnu)")
    parser.add_argument("--avx2", action="store_true", help="Enable -C target-feature=+avx2 on x86_64")
    args = parser.parse_args()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    audit_target(repo_root, args.target, args.avx2)


if __name__ == "__main__":
    main()
