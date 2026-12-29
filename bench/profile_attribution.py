#!/usr/bin/env python3
"""Inclusive-time attribution from a macOS `sample` call graph.

Each sample counts once per function, at its outermost occurrence on the stack, so the
percentages are inclusive time. Used for the profile in analysis/f256_evaluation.md.

Usage:
  cargo build --release            # in crates/bivine-kem, ideally --no-default-features --features std
  sample <pid> 10 -file out.txt    # while the benchmark runs
  python3 bench/profile_attribution.py out.txt [REGEX]   # REGEX filters function names
"""
import re, sys, collections
def parse(path):
    lines = open(path).read().split('\n')
    start = next(i for i,l in enumerate(lines) if l.startswith('Call graph:'))
    nodes = []  # (depth, count, name)
    for l in lines[start+1:]:
        if not l.strip(): break
        m = re.match(r'^([ +!:|]*)(\d+) (.*)$', l)
        if not m: continue
        depth = len(m.group(1))
        name = m.group(3)
        name = re.sub(r'\s+\(in [^)]*\).*$', '', name)
        name = re.sub(r'\s+\+ \d+.*$', '', name).strip()
        name = re.sub(r'^_RN[A-Za-z0-9_]*?bivine_kem\d*', '', name)
        nodes.append((depth, int(m.group(2)), name))
    # build tree
    root = {'name':'ROOT','count':0,'children':[]}
    stack=[(-1,root)]
    for d,c,n in nodes:
        node={'name':n,'count':c,'children':[]}
        while stack[-1][0] >= d: stack.pop()
        stack[-1][1]['children'].append(node)
        stack.append((d,node))
    return root
def inclusive(root):
    # total inclusive samples per function name (count each sample once per stack: take outermost occurrence)
    tot=collections.Counter()
    def walk(node, seen):
        n=node['name']
        if n not in seen:
            tot[n]+=node['count']
            seen=seen|{n}
        for ch in node['children']: walk(ch, seen)
    for ch in root['children']: walk(ch, frozenset())
    return tot
root=parse(sys.argv[1])
tot=inclusive(root)
total=sum(ch['count'] for ch in root['children'])
pat = sys.argv[2] if len(sys.argv)>2 else '.'
for n,c in tot.most_common():
    if re.search(pat,n): print(f"{c:6d} {100*c/total:5.1f}%  {n[:110]}")
