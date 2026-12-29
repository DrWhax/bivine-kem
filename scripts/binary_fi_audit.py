#!/usr/bin/env python3
"""
Binary-level ARM64 instruction-skip fault-injection audit (`scripts/binary_fi_audit.py`).

Builds `examples/fi_target.rs` in release mode (ARM64 Mach-O), disassembles the decapsulation
code with `objdump -d`, and for every branch / compare / select instruction (`TARGET_MNEMONICS`)
in the audited symbols patches that one instruction to `NOP` (0xD503201F) in a copy of the
binary, ad-hoc signs it with `codesign`, and runs one scenario. Every target is tried (no
sampling).

Campaigns (scenario of `fi_target`, audited symbols):

  MASKED_FO_INVALID     masked `decaps_masked_dfa_inner`, its outlined closures and the masked
                        helpers in `MASKED_HELPERS`, on an FO-invalid ciphertext;
  MASKED_CORRUPT_SHARE  the same symbols, valid ciphertext and one corrupted secret share;
  CORE_PLAIN            `kem::decaps` (the shared core `decaps_core` inlined for
                        `StreamingPasses`) plus every shared core function, FO-invalid ciphertext;
  CORE_EXPANDED         `kem::decaps_expanded` (`ExpandedPasses`) plus the shared core functions;
  CORE_BAREMETAL        `decaps_core::<StreamPasses>`, `decaps_baremetal{,_inner}` plus the
                        shared core functions.

Oracle. The FO-invalid ciphertext `C' = sum r_i M_i + U V'^T` decodes to the encapsulated `r`
and fails the re-encryption check, so the key a faulted decapsulation could wrongly release is
`ss_accept = H(SS, pk_hash, r, C')`, which `fi_target` knows. A run is critical if it outputs
`ss_accept` (exit 99), at least 4 bytes of it in place (97, a torn output mux), or, in the
corrupted-share campaign, returns `Ok` at all (98). (Comparing a merely tampered ciphertext
against the original key would not work: the shared secret hashes the ciphertext, so even a full
FO bypass could not reproduce the original key.)

Outcomes: FAULT_DETECTED (an error was returned), SAFE_REJECT (the unfaulted output),
OTHER_OUTPUT (a different 32-byte key that matches `ss_accept` in fewer than 4 bytes),
SAFE_CRASH (the process died), TIMEOUT, and the CRITICAL_* classes above. The audit fails on any
CRITICAL_* outcome.

Usage: python3 scripts/binary_fi_audit.py [--jobs N] [--campaign NAME ...]
"""

import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRATE_DIR = os.path.join(ROOT, "crates", "bivine-kem")
BIN_PATH = os.path.join(CRATE_DIR, "target", "release", "examples", "fi_target")
ARM64_NOP = b"\x1f\x20\x03\xd5"  # 0xD503201F little-endian

TARGET_MNEMONICS = {
    "cbz", "cbnz", "tbz", "tbnz",
    "b.eq", "b.ne", "b.hs", "b.lo", "b.hi", "b.ls", "b.ge", "b.lt", "b.gt", "b.le",
    "csel", "cset", "csinc", "cmp", "tst",
}

# Standalone helpers on the masked decision / key-integrity path.
MASKED_HELPERS = ("verify_share_mac_masked", "sec_mux3_bytes", "sec_mux3_32", "sec_and3_u64", "sec_or3_u64")
# Runtime plumbing with no checks or selections of its own.
EXCLUDE = ("drop_glue", "thread", "backtrace", "try_from_fn")

CORE_FN = "11decaps_core11decaps_core"  # v0-mangled path of the generic `decaps_core::decaps_core`


def is_masked(s):
    return "decaps_masked_dfa_inner" in s or any(p in s for p in MASKED_HELPERS)


def is_core_shared(s):
    """Every other function of the `decaps_core` module, and the `PublicPasses` impls."""
    return ("11decaps_core" in s and CORE_FN not in s) or "PublicPasses" in s


def is_plain(s):
    return s.endswith("3kem6decaps") or ("decaps_with" in s and "StreamingPasses" in s) or (
        CORE_FN in s and "StreamingPasses" in s
    )


def is_expanded(s):
    return s.endswith("3kem15decaps_expanded") or ("decaps_with" in s and "ExpandedPasses" in s) or (
        CORE_FN in s and "ExpandedPasses" in s
    )


def is_baremetal(s):
    return "16decaps_baremetal" in s or "22decaps_baremetal_inner" in s or (CORE_FN in s and "StreamPasses" in s)


# (label, fi_target argument, primary-symbol predicate, include the shared core functions)
CAMPAIGNS = [
    ("MASKED_FO_INVALID", None, is_masked, False),
    ("MASKED_CORRUPT_SHARE", "--corrupt-share", is_masked, False),
    ("CORE_PLAIN", "--core-plain", is_plain, True),
    ("CORE_EXPANDED", "--core-expanded", is_expanded, True),
    ("CORE_BAREMETAL", "--core-baremetal", is_baremetal, True),
]

OUTCOMES = (
    "FAULT_DETECTED", "SAFE_REJECT", "OTHER_OUTPUT", "SAFE_CRASH", "TIMEOUT",
    "CRITICAL_BYPASS_LEAK", "CRITICAL_PARTIAL_LEAK", "CRITICAL_MAC_BYPASS",
)
CRITICAL = {"CRITICAL_BYPASS_LEAK": 99, "CRITICAL_PARTIAL_LEAK": 97, "CRITICAL_MAC_BYPASS": 98}


def text_section(bin_path):
    """`__TEXT,__text` vmaddr and file offset, from `otool -l`."""
    out = subprocess.check_output(["otool", "-l", bin_path], text=True)
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "sectname __text" and lines[i + 1].strip() == "segname __TEXT":
            fields = {}
            for l in lines[i + 2:i + 12]:
                parts = l.split()
                if len(parts) == 2:
                    fields[parts[0]] = parts[1]
            return int(fields["addr"], 16), int(fields["offset"])
    raise RuntimeError("could not find __TEXT,__text with otool -l")


def disassemble(bin_path):
    """{symbol: (instruction count, [(addr, word_hex, mnemonic, operands)] FI targets)}."""
    out = subprocess.check_output(["objdump", "-d", bin_path], text=True)
    insn_re = re.compile(r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{8})\s+([a-z0-9.]+)\s*(.*)$")
    funcs, cur = {}, None
    for line in out.splitlines():
        if line.endswith(":") and "<" in line:
            sym = line.split("<", 1)[1].rstrip(">:")
            cur = None if any(x in sym for x in EXCLUDE) else funcs.setdefault(sym, [0, []])
            continue
        if cur is None:
            continue
        m = insn_re.match(line)
        if m:
            cur[0] += 1
            if m.group(3).lower() in TARGET_MNEMONICS:
                cur[1].append((int(m.group(1), 16), m.group(2), m.group(3).lower(), m.group(4).strip()))
    return funcs


def run(path, arg):
    cmd = [path] + ([arg] if arg else [])
    return subprocess.run(cmd, capture_output=True, text=True, timeout=5.0)


def classify(res, baseline_out):
    out = res.stdout.strip()
    for name, code in CRITICAL.items():
        if res.returncode == code or name in out:
            return name
    if "FAULT_DETECTED" in out:
        return "FAULT_DETECTED"
    if res.returncode != 0 or not out.startswith("OUT="):
        return "SAFE_CRASH"
    return "SAFE_REJECT" if out.split()[0] == baseline_out else "OTHER_OUTPUT"


def trial(job):
    orig, off, arg, baseline_out, workdir, idx = job
    path = os.path.join(workdir, f"fi_{idx}")
    patched = bytearray(orig)
    patched[off:off + 4] = ARM64_NOP
    with open(path, "wb") as f:
        f.write(patched)
    os.chmod(path, 0o755)
    subprocess.run(["codesign", "-f", "-s", "-", path], capture_output=True, check=True)
    try:
        return classify(run(path, arg), baseline_out)
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    finally:
        os.remove(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=min(8, max(1, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--campaign", action="append", help="run only these campaigns")
    args = ap.parse_args()

    print("=" * 100)
    print("ARM64 BINARY INSTRUCTION-SKIP FAULT-INJECTION AUDIT (masked decaps and the shared decaps core)")
    print("=" * 100)
    subprocess.run(["cargo", "build", "--release", "--example", "fi_target"], cwd=CRATE_DIR, check=True)

    res = run(BIN_PATH, "--valid")
    assert res.returncode == 0 and "VALID_OK" in res.stdout, f"unfaulted --valid failed: {res.stdout}"
    print("  Baseline --valid: VALID_OK (masked, plain, expanded and bare-metal decaps)")

    vmaddr, fileoff = text_section(BIN_PATH)
    funcs = disassemble(BIN_PATH)
    with open(BIN_PATH, "rb") as f:
        orig = bytes(f.read())

    shared = {s: v for s, v in funcs.items() if is_core_shared(s) and v[1]}
    total, critical, all_counts = 0, 0, {}
    for label, arg, pred, with_shared in CAMPAIGNS:
        if args.campaign and label not in args.campaign:
            continue
        base = run(BIN_PATH, arg)
        expect = "FAULT_DETECTED" if label == "MASKED_CORRUPT_SHARE" else "NOT_ACCEPTED"
        assert base.returncode == 0 and expect in base.stdout, f"{label}: unfaulted run gave {base.stdout!r}"
        baseline_out = base.stdout.split()[0]

        primary = {s: v for s, v in funcs.items() if pred(s) and v[1]}
        if not primary:
            raise RuntimeError(f"{label}: no symbols matched; did inlining change? Update the predicates.")
        syms = dict(primary)
        if with_shared:
            syms.update(shared)
        print(f"\n  [{label}] scenario {arg or '(default)'}; unfaulted: {base.stdout.strip()[:90]}")
        for s, (n, t) in sorted(syms.items(), key=lambda kv: -len(kv[1][1])):
            tag = "shared" if s in shared and s not in primary else "primary"
            print(f"    {len(t):5d} targets / {n:6d} insns  [{tag}] {s[:110]}")

        jobs = []
        with tempfile.TemporaryDirectory(prefix="bivine_fi_") as workdir:
            for s, (_, targets) in sorted(syms.items()):
                for addr, word, mnem, ops in targets:
                    off = fileoff + (addr - vmaddr)
                    assert orig[off:off + 4] == int(word, 16).to_bytes(4, "little"), f"offset mismatch at 0x{addr:x}"
                    jobs.append(((orig, off, arg, baseline_out, workdir, len(jobs)), (s, addr, mnem, ops)))
            counts = dict.fromkeys(OUTCOMES, 0)
            with concurrent.futures.ThreadPoolExecutor(args.jobs) as ex:
                for (job, (s, addr, mnem, ops)), outcome in zip(jobs, ex.map(trial, [j for j, _ in jobs])):
                    counts[outcome] += 1
                    if outcome in CRITICAL:
                        print(f"    [!] {outcome} at 0x{addr:x} ({mnem} {ops}) in {s[:80]}")
        print(f"    {len(jobs)} trials: " + ", ".join(f"{k}={v}" for k, v in counts.items() if v))
        total += len(jobs)
        critical += sum(counts[k] for k in CRITICAL)
        all_counts[label] = counts

    print()
    for label, counts in all_counts.items():
        n = sum(counts.values())
        print(f"  {label:22s} {n:6d} trials, {sum(counts[k] for k in CRITICAL)} critical")
    if critical:
        print(f"\n  BINARY FI AUDIT FAILED: {critical}/{total} single-instruction skips released a key or bypassed a check")
        sys.exit(1)
    print(f"\n  BINARY FI AUDIT PASSED: 0/{total} critical outcomes across all campaigns")


if __name__ == "__main__":
    main()
