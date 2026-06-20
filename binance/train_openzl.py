#!/usr/bin/env python3
"""Train REAL OpenZL (CPU library) per column on the Binance data and measure the
trained compressor's ratio + speed -- the thing the fixed GPU prototype can't do.

For each extracted column we run `zli train` (greedy graph search over OpenZL's
transform graph: delta / transpose / tokenize / field-split / FSE-Huffman ...),
then compress with the trained plan and round-trip verify. Aggregated the same
way as overall.py / compare3.py so the trained ratio is directly comparable to
nvCOMP, the fixed OpenZL-GPU prototype, and the 16-core CPU baselines.

Usage: python train_openzl.py [trainer]     # trainer = greedy|full-split|bottom-up
"""
import os, sys, subprocess, glob, time, shutil

ZLI = '/home/elek/openzl/zli'
TRAINER = sys.argv[1] if len(sys.argv) > 1 else 'greedy'
COLS_DIR = sys.argv[2] if len(sys.argv) > 2 else 'binance_cols'
WORK = f'/tmp/ozl_train_{os.path.basename(COLS_DIR.rstrip("/"))}'
MAXSECS = '120'   # per-column training time cap

# profile derived from element width: typed numeric so the trainer can apply
# numeric transforms (floats given le-u64 so the graph can pick byte-plane
# transpose); bytes/bools as serial (the u8 profile crashes the trainer).
def profile_for(width):
    return {'8': 'le-u64', '4': 'le-u32', '2': 'le-u16'}.get(width, 'serial')

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)

os.makedirs(WORK, exist_ok=True)
files = sorted(glob.glob(f'{COLS_DIR}/*.w*'))
tot = comp_tot = 0
ct_tot = dt_tot = 0.0
print(f"{'column':20s} {'profile':8s} | {'ratio':>7s} | {'compress':>10s} | {'decompress':>10s} | rt")
print('-'*74)
for f in files:
    base = os.path.basename(f)
    prof = profile_for(f.split('.w')[-1])
    n = os.path.getsize(f)
    sd = f'{WORK}/{base}.samples'; os.makedirs(sd, exist_ok=True)
    shutil.copy(f, sd)
    zc = f'{WORK}/{base}.zc'; outc = f'{WORK}/{base}.zc.out'; back = f'{WORK}/{base}.back'

    if not (os.path.exists(zc) and os.path.getsize(zc) > 0):   # reuse if already trained
        r = run([ZLI, 'train', sd, '-p', prof, '-t', TRAINER, '--max-time-secs', MAXSECS, '-o', zc, '-f'])
        if not (os.path.exists(zc) and os.path.getsize(zc) > 0):
            print(f"{base:20s} {prof:8s} | TRAIN FAILED: {r.stderr.strip()[:60]}"); continue

    # compress with the trained compressor only (-c); passing -p too is an error
    t = time.perf_counter(); run([ZLI, 'compress', f, '-c', zc, '-o', outc, '-f']); ct = time.perf_counter()-t
    c = os.path.getsize(outc)
    t = time.perf_counter(); run([ZLI, 'decompress', outc, '-o', back, '-f']); dt = time.perf_counter()-t
    ok = os.path.exists(back) and open(back,'rb').read() == open(f,'rb').read()

    tot += n; comp_tot += c; ct_tot += ct; dt_tot += dt
    cg, dg = (n/1e9)/ct, (n/1e9)/dt
    print(f"{base:20s} {prof:8s} | {n/c:6.2f}x | {cg:6.2f} GB/s | {dg:6.2f} GB/s | {'OK' if ok else 'X'}")

print('-'*74)
print(f"{'WHOLE (trained '+TRAINER+')':29s} | {tot/comp_tot:6.2f}x | "
      f"{(tot/1e9)/ct_tot:6.2f} GB/s | {(tot/1e9)/dt_tot:6.2f} GB/s   (CPU, zli wall-clock)")
print(f"\n75 MB uncompressed -> {comp_tot/1e6:.2f} MB compressed (trained OpenZL, {TRAINER})")
