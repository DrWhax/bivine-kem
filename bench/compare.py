#!/usr/bin/env python3
"""Best-of-N benchmarks for bivine-kem, optionally interleaved with a baseline revision.

The crate's benchmark binary (`cargo run --release` in `crates/bivine-kem`) prints one line per
parameter set. A single run is noisy on a shared machine, so this script runs the binary several
times and reports the minimum of every column, plus the spread between runs.

With `--baseline REV`, it also builds REV in a temporary git worktree and alternates the two
binaries (baseline, current, baseline, current, ...), so that background load affects both
equally. It then prints the change per column. Rows are matched by parameter-set name; if the
two revisions use different parameters for a name, the row is marked, because the comparison is
then between different instances.

Examples:
  python3 bench/compare.py                       # current tree, best of 3
  python3 bench/compare.py --runs 5
  python3 bench/compare.py --baseline HEAD       # uncommitted changes vs. last commit
  python3 bench/compare.py --baseline 32a59b9 --runs 3

The README and paper tables (Section 5.2) use the "best" columns.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATE = Path("crates/bivine-kem")

LINE = re.compile(r"^(?P<name>BiVine-\S+)\s*\|\s*o=\s*(?P<o>\d+)\s+n=\s*(?P<n>\d+)\s+K=\s*(?P<k>\d+)\s+rE=\s*(?P<re>\d+)")
PAIR = re.compile(r"(Enc|Dec|Mask)=\s*([\d.]+)/\s*([\d.]+)ms")
SINGLE = re.compile(r"(KG|M5|BM|XOF)=\s*([\d.]+)ms")
SIZE = re.compile(r"PK=\s*([\d.]+)KB\s+CT=\s*([\d.]+)KB")

COLUMNS = [  # (key, header)
    ("KG", "KeyGen"),
    ("Enc_s", "Encaps"), ("Enc_x", "Encaps (pre-exp.)"),
    ("Dec_s", "Decaps"), ("Dec_x", "Decaps (pre-exp.)"),
    ("Mask_s", "Masked"), ("Mask_x", "Masked (pre-exp.)"), ("M5", "Masked, 5 shares"),
    ("BM", "Bare metal"),
]


def build(tree: Path, target_dir: Path) -> Path:
    env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir))
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=tree / CRATE, env=env, check=True)
    exe = target_dir / "release" / "bivine-kem"
    if not exe.exists():
        sys.exit(f"benchmark binary not found at {exe}")
    return exe


def run_once(exe: Path) -> dict:
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    rows = {}
    for line in out.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        vals = {k: float(v) for k, v in SINGLE.findall(line)}
        for k, a, b in PAIR.findall(line):
            vals[k + "_s"], vals[k + "_x"] = float(a), float(b)
        sz = SIZE.search(line)
        rows[m["name"]] = {
            "params": (int(m["o"]), int(m["n"]), int(m["k"]), int(m["re"])),
            "sizes": (float(sz[1]), float(sz[2])) if sz else None,
            "vals": vals,
        }
    if not rows:
        sys.exit(f"no benchmark lines parsed from {exe}")
    return rows


def summarize(runs: list) -> dict:
    """Per set and column: (best, worst) over runs."""
    out = {}
    for name in runs[0]:
        cols = {}
        for key, _ in COLUMNS:
            xs = [r[name]["vals"][key] for r in runs if name in r and key in r[name]["vals"]]
            if xs:
                cols[key] = (min(xs), max(xs))
        out[name] = {"params": runs[0][name]["params"], "sizes": runs[0][name]["sizes"], "cols": cols}
    return out


def fmt(x: float) -> str:
    return f"{x:,.1f}" if x >= 100 else f"{x:.2f}"


def print_single(summary: dict, n_runs: int) -> None:
    note = " (spread = worst/best - 1)" if n_runs > 1 else ""
    print(f"\nBest of {n_runs} runs, milliseconds{note}:\n")
    print("| Set | (o, n, K, r_E) | PK / CT (KB) | " + " | ".join(h for _, h in COLUMNS) + " |")
    print("|---|---|---|" + "---:|" * len(COLUMNS))
    for name, s in summary.items():
        cells = []
        for key, _ in COLUMNS:
            if key in s["cols"]:
                best, worst = s["cols"][key]
                spread = f" (±{(worst / best - 1) * 100:.0f}%)" if n_runs > 1 else ""
                cells.append(fmt(best) + spread)
            else:
                cells.append("—")
        pk, ct = s["sizes"] or (0, 0)
        print(f"| {name} | {s['params']} | {pk:,.1f} / {ct:.1f} | " + " | ".join(cells) + " |")


def print_compare(base: dict, cur: dict, n_runs: int, rev: str) -> None:
    print(f"\nBest of {n_runs} interleaved runs, milliseconds: {rev} -> working tree (change):\n")
    print("| Set | " + " | ".join(h for _, h in COLUMNS) + " |")
    print("|---|" + "---:|" * len(COLUMNS))
    notes = []
    for name, s in cur.items():
        if name not in base:
            continue
        b = base[name]
        cells = []
        for key, _ in COLUMNS:
            if key in s["cols"] and key in b["cols"]:
                o, n = b["cols"][key][0], s["cols"][key][0]
                cells.append(f"{fmt(o)} -> {fmt(n)} ({(n / o - 1) * 100:+.0f}%)")
            elif key in s["cols"]:
                cells.append(f"new: {fmt(s['cols'][key][0])}")
            else:
                cells.append("—")
        mark = ""
        if b["params"] != s["params"]:
            mark = " *"
            notes.append(f"* {name}: parameters differ, {b['params']} -> {s['params']}")
        print(f"| {name}{mark} | " + " | ".join(cells) + " |")
    for line in notes:
        print(line)
    print("\nColumns whose code did not change still move between runs; read changes of a few "
          "percent as noise unless they repeat.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=3, help="runs per binary (default 3)")
    ap.add_argument("--baseline", metavar="REV", help="git revision to compare against, built in a temporary worktree")
    args = ap.parse_args()

    current = build(ROOT, ROOT / CRATE / "target")
    if not args.baseline:
        runs = []
        for i in range(args.runs):
            print(f"run {i + 1}/{args.runs} ...", file=sys.stderr, flush=True)
            runs.append(run_once(current))
        print_single(summarize(runs), args.runs)
        return

    with tempfile.TemporaryDirectory(prefix="bivine-bench-") as tmp:
        wt = Path(tmp) / "baseline"
        subprocess.run(["git", "worktree", "add", "--detach", "--quiet", str(wt), args.baseline], cwd=ROOT, check=True)
        try:
            baseline = build(wt, Path(tmp) / "target")
            base_runs, cur_runs = [], []
            for i in range(args.runs):
                print(f"run {i + 1}/{args.runs} ...", file=sys.stderr, flush=True)
                base_runs.append(run_once(baseline))
                cur_runs.append(run_once(current))
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=ROOT, check=False)
    print_compare(summarize(base_runs), summarize(cur_runs), args.runs, args.baseline)


if __name__ == "__main__":
    main()
