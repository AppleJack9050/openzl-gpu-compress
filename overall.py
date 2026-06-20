#!/usr/bin/env python3
"""Overall nvCOMP vs OpenZL-GPU on a WHOLE dataset (all columns aggregated).

Usage: python overall.py ['<glob>']     # default 'mx_*.w*'

Runs bench_resident on every <col>.w<W> file, then for each engine sums the
compressed bytes and per-column GPU times into one dataset-wide ratio and
throughput. 'best' = the engine's best-ratio codec per column (realistic
per-column-configured deployment). Grouped by width: W=1 byte streams
(strings/flags) vs fixed-width numeric (int/float).
"""
import subprocess, glob, os, sys

PATTERN = sys.argv[1] if len(sys.argv) > 1 else 'mx_*.w*'
FILES = sorted(glob.glob(PATTERN))
if not FILES: sys.exit(f"no files match {PATTERN}")

results = {}
for f in FILES:
    W = f.split('.w')[-1]
    out = subprocess.check_output(['./bench_resident', f, W], text=True)
    rows = []
    for line in out.splitlines():
        p = [c.strip() for c in line.split('|')]
        if len(p) == 6 and p[2].endswith('x'):
            rows.append((p[0], p[1], float(p[2][:-1]),
                         float(p[3].split()[0]), float(p[4].split()[0])))
    results[f] = rows

def width(f): return int(f.split('.w')[-1])

def agg(files, pick):
    tot = sum(os.path.getsize(f) for f in files)
    cbytes = ct = dt = 0.0
    for f in files:
        n = os.path.getsize(f)
        _, ratio, c, d = pick(f, results[f])
        cbytes += n / ratio
        ct += (n/1e9) / c
        dt += (n/1e9) / d
    return tot, tot/cbytes, (tot/1e9)/ct, (tot/1e9)/dt

def best(engine):
    return lambda f, rows: max((r for r in rows if r[0]==engine), key=lambda r: r[2])[1:]
def uniform(engine, algo):
    return lambda f, rows: next(r for r in rows if r[0]==engine and r[1]==algo)[1:]

subsets = [
    ("WHOLE dataset",                 FILES),
    ("fixed-width numeric (int/float)", [f for f in FILES if width(f) > 1]),
    ("byte streams (strings/flags)",    [f for f in FILES if width(f) == 1]),
]
for title, files in subsets:
    if not files: continue
    mb = sum(os.path.getsize(f) for f in files)/1e6
    print(f"\n=== {title}: {len(files)} cols, {mb:.0f} MB uncompressed ===")
    print(f"{'engine / strategy':34s} | {'ratio':>6s} | {'compress':>11s} | {'decompress':>11s}")
    print('-'*74)
    for label, pick in [
        ("nvCOMP  (best codec per column)",   best('nvCOMP')),
        ("nvCOMP  (uniform Zstd)",            uniform('nvCOMP','Zstd')),
        ("OpenZL-GPU (best pipeline/column)", best('OpenZL-GPU')),
    ]:
        _, r, c, d = agg(files, pick)
        print(f"{label:34s} | {r:5.2f}x | {c:6.1f} GB/s | {d:6.1f} GB/s")
