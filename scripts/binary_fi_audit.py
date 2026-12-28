#!/usr/bin/env python3
"""
Real Binary-Level ARM64 Machine-Code Instruction-Skip Fault Injection Audit
(`scripts/binary_fi_audit.py`).

Compiles `examples/fi_target.rs` in `--release` mode to real ARM64 Mach-O machine code,
disassembles `decaps_masked_dfa_inner` AND every closure / helper LLVM outlined out of it
(`verify_one_masked3`, `check_eq3_bit`, `verify_share_mac_masked`, `sec_mux3_*`, ...; see
`HELPER_PATTERNS`) via `objdump -d`, identifies branch/check/compare/select
instructions (`cbz`, `cbnz`, `b.eq`, `b.ne`, `tbz`, `tbnz`, `csel`, `cset`, `csinc`, `cmp`, `tst`),
patches each 4-byte instruction to ARM64 `NOP` (`0xD503201F`) on a temporary binary copy,
ad-hoc signs it with `codesign`, and executes two live CPU campaigns:
  1. Tampered Ciphertext Campaign (main body: 200 sampled trials incl. exhaustive 100-target
     epilogue; outlined closures/helpers: exhaustive): verifies ZERO single-instruction skips can
     leak the valid shared secret `ss_enc`.
  2. Corrupted Share Campaign (main body: early MAC + exhaustive 100-target epilogue; outlined
     closures/helpers: exhaustive): verifies ZERO single-instruction skips can bypass share-MAC /
     late-MAC checks and return `Ok`.

Earlier versions audited only the single longest symbol, i.e. the main body, and never patched an
instruction inside the outlined FO re-encryption check, the triple-check closure, or the share-MAC
verifier.
"""

import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRATE_DIR = os.path.join(ROOT, "crates", "bivine-kem")
BIN_PATH = os.path.join(CRATE_DIR, "target", "release", "examples", "fi_target")
PATCH_PATH = os.path.join(CRATE_DIR, "target", "release", "examples", ".fi_target_patched")
ARM64_NOP = b"\x1f\x20\x03\xd5"  # 0xD503201F little-endian

TARGET_MNEMONICS = {
    "cbz", "cbnz", "tbz", "tbnz",
    "b.eq", "b.ne", "b.hs", "b.lo", "b.hi", "b.ls", "b.ge", "b.lt", "b.gt", "b.le",
    "csel", "cset", "csinc", "cmp", "tst",
}


def get_text_vmaddr_and_fileoff(bin_path: str):
    """Parse Mach-O __TEXT,__text vmaddr and file offset via `otool -l`."""
    out = subprocess.check_output(["otool", "-l", bin_path], text=True)
    in_text_sect = False
    vmaddr = None
    fileoff = None
    for line in out.splitlines():
        s = line.strip()
        if s == "sectname __text":
            in_text_sect = True
        elif in_text_sect and s.startswith("addr "):
            vmaddr = int(s.split()[1], 16)
        elif in_text_sect and s.startswith("offset "):
            fileoff = int(s.split()[1], 10)
            break
    if vmaddr is None or fileoff is None:
        raise RuntimeError("Could not parse Mach-O __TEXT,__text section via otool -l")
    return vmaddr, fileoff


# Security-critical code LLVM may outline out of `decaps_masked_dfa_inner`: its closures
# (mangled `__RNC...decaps_masked_dfa_inner...`, e.g. `verify_one_masked3`, `check_eq3_bit`) and
# standalone helpers on the decision / MAC path. Thread-spawn, drop-glue, backtrace, and
# `array::try_from_fn` plumbing is excluded (no checks or selections).
HELPER_PATTERNS = ("verify_share_mac_masked", "sec_mux3_bytes", "sec_mux3_32", "sec_and3_u64", "sec_or3_u64")
EXCLUDE_PATTERNS = ("drop_glue", "thread", "backtrace", "try_from_fn")


def is_closure_of_decaps(sym: str) -> bool:
    return sym.startswith("__RNC") and "decaps_masked_dfa_inner" in sym


def find_decaps_instructions(bin_path: str):
    """Disassemble via `objdump -d`; return {symbol: (all_insns, target_insns)} for the main
    `decaps_masked_dfa_inner` body, its outlined closures, and `HELPER_PATTERNS` helpers."""
    out = subprocess.check_output(["objdump", "-d", bin_path], text=True)
    insn_re = re.compile(r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{8})\s+([a-z0-9.]+)\s*(.*)$")
    funcs = {}
    cur = None
    for line in out.splitlines():
        if line.endswith(":") and "<" in line:
            sym = line.split("<", 1)[1].rstrip(">:")
            wanted = (
                ("decaps_masked_dfa_inner" in sym or any(p in sym for p in HELPER_PATTERNS))
                and not any(x in sym for x in EXCLUDE_PATTERNS)
            )
            cur = funcs.setdefault(sym, ([], [])) if wanted else None
            continue
        if cur is None:
            continue
        m = insn_re.match(line)
        if m:
            insn = (int(m.group(1), 16), m.group(2), m.group(3).lower(), m.group(4).strip())
            cur[0].append(insn)
            if insn[2] in TARGET_MNEMONICS:
                cur[1].append(insn)
    return funcs


def run_campaign(orig_bytes, vmaddr, fileoff, selected, cli_args, label):
    counts = {
        "FAULT_DETECTED": 0,
        "SAFE_REJECT": 0,
        "SAFE_CRASH": 0,
        "TIMEOUT": 0,
        "CRITICAL_MAC_BYPASS": 0,
        "CRITICAL_BYPASS_LEAK": 0,
    }
    for addr, word_hex, mnem, ops in selected:
        off = fileoff + (addr - vmaddr)
        expected_word = int(word_hex, 16).to_bytes(4, "little")
        assert orig_bytes[off:off + 4] == expected_word, (
            f"Mach-O offset mismatch at 0x{addr:x}: file={orig_bytes[off:off+4].hex()} != {expected_word.hex()}"
        )

        patched = bytearray(orig_bytes)
        patched[off:off + 4] = ARM64_NOP
        with open(PATCH_PATH, "wb") as f:
            f.write(patched)
        os.chmod(PATCH_PATH, 0o755)

        subprocess.run(
            ["codesign", "-f", "-s", "-", PATCH_PATH],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        try:
            res = subprocess.run([PATCH_PATH, *cli_args], capture_output=True, text=True, timeout=2.0)
            out = res.stdout.strip()
            if res.returncode == 99 or "CRITICAL_BYPASS_LEAK" in out:
                counts["CRITICAL_BYPASS_LEAK"] += 1
                print(f"  [!] [{label}] BYPASS LEAK at 0x{addr:x} ({mnem} {ops})!")
            elif res.returncode == 98 or "CRITICAL_MAC_BYPASS" in out:
                counts["CRITICAL_MAC_BYPASS"] += 1
                print(f"  [!] [{label}] MAC BYPASS at 0x{addr:x} ({mnem} {ops})!")
            elif "FAULT_DETECTED" in out:
                counts["FAULT_DETECTED"] += 1
            elif "SAFE_REJECT" in out:
                counts["SAFE_REJECT"] += 1
            else:
                counts["SAFE_CRASH"] += 1
        except subprocess.TimeoutExpired:
            counts["TIMEOUT"] += 1

    print(f"\n  [{label}] Executed {len(selected)} real ARM64 hardware NOP instruction-skip trials:")
    for k, v in counts.items():
        print(f"    {k:22s}: {v}")
    return counts


def main():
    print("=" * 100)
    print("REAL ARM64 BINARY-LEVEL INSTRUCTION-SKIP FAULT INJECTION AUDIT (`decaps_masked_dfa_inner`)")
    print("=" * 100)

    # 1. Build release fi_target binary
    subprocess.run(
        ["cargo", "build", "--release", "--example", "fi_target"],
        cwd=CRATE_DIR,
        check=True,
    )

    # 2. Sanity-check unfaulted baselines (valid CT, tampered CT, corrupted share)
    r_val = subprocess.run([BIN_PATH, "--valid"], capture_output=True, text=True, check=True)
    assert "VALID_OK" in r_val.stdout, f"Unfaulted valid CT failed: {r_val.stdout}"
    r_bad = subprocess.run([BIN_PATH], capture_output=True, text=True, check=True)
    assert "SAFE_REJECT" in r_bad.stdout, f"Unfaulted tampered CT unexpected: {r_bad.stdout}"
    r_cor = subprocess.run([BIN_PATH, "--corrupt-share"], capture_output=True, text=True, check=True)
    assert "FAULT_DETECTED" in r_cor.stdout, f"Unfaulted corrupted share unexpected: {r_cor.stdout}"
    print(
        f"  Baselines: --valid -> {r_val.stdout.strip()} | tampered -> {r_bad.stdout.strip()} "
        f"| --corrupt-share -> {r_cor.stdout.strip()}"
    )

    # 3. Locate __TEXT,__text mapping and disassemble decaps_masked_dfa_inner + outlined code
    vmaddr, fileoff = get_text_vmaddr_and_fileoff(BIN_PATH)
    funcs = find_decaps_instructions(BIN_PATH)
    main_syms = [s for s in funcs if s.endswith("decaps_masked_dfa_inner")]
    if len(main_syms) != 1 or not funcs[main_syms[0]][1]:
        raise RuntimeError(f"Expected exactly one decaps_masked_dfa_inner body, found {main_syms}")
    func_name = main_syms[0]
    all_insns, target_insns = funcs[func_name]
    outlined = {
        s: v for s, v in funcs.items()
        if s != func_name and v[1] and (is_closure_of_decaps(s) or any(p in s for p in HELPER_PATTERNS))
    }
    if not any(is_closure_of_decaps(s) for s in outlined):
        print("  NOTE: no outlined decaps closures found (all inlined into the main body)")

    print(f"  Symbol: {func_name}")
    print(f"  Total ARM64 insns in function: {len(all_insns)} | Branch/Compare/Select FI targets: {len(target_insns)}")
    for s, (a, t) in sorted(outlined.items(), key=lambda kv: -len(kv[1][1])):
        print(f"  Outlined: {s} | insns: {len(a)} | FI targets: {len(t)} (exhaustive)")
    outlined_targets = [insn for _, (_, t) in sorted(outlined.items()) for insn in t]

    with open(BIN_PATH, "rb") as f:
        orig_bytes = bytearray(f.read())

    # Campaign 1 (Tampered CT): first 40 (early MAC/Freivalds) + 60 middle + exhaustive last 100 (FO/CFI/SecMux/late_mac)
    if len(target_insns) <= 200:
        selected_ct = target_insns
    else:
        mid_pool = target_insns[40:-100]
        step = max(1, len(mid_pool) // 60)
        selected_ct = target_insns[:40] + mid_pool[::step][:60] + target_insns[-100:]

    # Campaign 2 (Corrupted Share): first 40 (early MAC check) + exhaustive last 100 (late_mac / redundant exit check)
    if len(target_insns) <= 140:
        selected_share = target_insns
    else:
        selected_share = target_insns[:40] + target_insns[-100:]
    selected_ct = selected_ct + outlined_targets
    selected_share = selected_share + outlined_targets

    try:
        c_ct = run_campaign(orig_bytes, vmaddr, fileoff, selected_ct, [], "TAMPERED_CT")
        c_sh = run_campaign(
            orig_bytes, vmaddr, fileoff, selected_share, ["--corrupt-share"], "CORRUPT_SHARE"
        )
    finally:
        if os.path.exists(PATCH_PATH):
            os.remove(PATCH_PATH)

    total_trials = len(selected_ct) + len(selected_share)
    total_bypasses = (
        c_ct["CRITICAL_BYPASS_LEAK"]
        + c_ct["CRITICAL_MAC_BYPASS"]
        + c_sh["CRITICAL_BYPASS_LEAK"]
        + c_sh["CRITICAL_MAC_BYPASS"]
    )
    assert total_bypasses == 0, f"CRITICAL: {total_bypasses} instruction skips bypassed FO/CFI/MAC!"
    print(
        f"\n  BINARY FI AUDIT PASSED: 0/{total_trials} CRITICAL BYPASSES across real compiled ARM64 machine code!"
    )


if __name__ == "__main__":
    main()
