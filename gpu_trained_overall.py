#!/usr/bin/env python3
"""Whole-dataset result for the GPU-accelerated trained pipeline (bench_trained_gpu):
run it per column, take each column's BEST round-trip-verified chain, and aggregate
the same way as overall.py / compare3.py (sum compressed bytes; sum per-column GPU
times). Directly comparable to nvCOMP, fixed OpenZL-GPU, 16-core CPU, trained-CPU.

Usage: python gpu_trained_overall.py ['<glob>']    # default binance/binance_cols/*.w*
"""
import subprocess, glob, os, sys, re

PATTERN = sys.argv[1] if len(sys.argv) > 1 else 'binance/binance_cols/*.w*'
KNEE = sys.argv[2] if len(sys.argv) > 2 else '0.90'   # decompress-optimization knee
FILES = sorted(glob.glob(PATTERN))
if not FILES: sys.exit(f"no files match {PATTERN}")

best = {}
for f in FILES:
    W = f.split('.w')[-1]
    out = subprocess.check_output(['./bench_trained_gpu', f, W, KNEE], text=True)
    m = re.search(r'BEST GPU-trained: (.+?) -> nvCOMP (\S+)\s+=\s+([\d.]+)x\s+@\s+([\d.]+) / ([\d.]+) GB/s', out)
    if not m: sys.exit(f"no BEST line for {f}:\n{out}")
    chain, algo, ratio, c, d = m.group(1), m.group(2), float(m.group(3)), float(m.group(4)), float(m.group(5))
    best[f] = (chain, algo, ratio, c, d)

tot = sum(os.path.getsize(f) for f in FILES)
cbytes = ct = dt = 0.0
print(f"{'column':22s} {'GPU-trained chain':26s} | {'ratio':>9s} | {'comp':>8s} | {'decomp':>8s}")
print('-'*86)
for f in FILES:
    chain, algo, ratio, c, d = best[f]
    n = os.path.getsize(f)
    cbytes += n/ratio
    if c > 0: ct += (n/1e9)/c
    if d > 0: dt += (n/1e9)/d
    print(f"{os.path.basename(f):22s} {chain+' -> '+algo:26s} | {ratio:8.2f}x | {c:5.1f} GB/s | {d:5.1f} GB/s")
print('-'*86)
print(f"{'WHOLE dataset (GPU-trained)':49s} | {tot/cbytes:8.2f}x | {(tot/1e9)/ct:5.1f} GB/s | {(tot/1e9)/dt:5.1f} GB/s")
print(f"\n{tot/1e6:.0f} MB -> {cbytes/1e6:.2f} MB")
