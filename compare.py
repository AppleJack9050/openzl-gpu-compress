#!/usr/bin/env python3
"""GPU (nvCOMP) vs CPU (cramjam) compression on the same parquet bytes.

GPU  : nvCOMP, 64 KB chunks (its parallel sweet spot) -- from ./nvcomp_bench.
CPU  : cramjam, single call on a large buffer (how CPU codecs are normally used);
       multicore = the file split into one contiguous block per core, so each
       thread does one big (GIL-releasing) call.  best-of-N timing, both sides.
"""
import sys, subprocess, time, cramjam, os
from concurrent.futures import ThreadPoolExecutor

FILE  = sys.argv[1] if len(sys.argv) > 1 else 'data.parquet'
ITERS = 3
NTHR  = os.cpu_count() or 16
POOL  = ThreadPoolExecutor(NTHR)

# ---- GPU: run the nvCOMP benchmark and parse its table ---------------------
def gpu_results(path):
    out = subprocess.check_output(['./nvcomp_bench', path], text=True)
    res = {}
    for line in out.splitlines():
        p = [c.strip() for c in line.split('|')]
        if len(p) == 6 and p[2].endswith('x'):
            res[p[0]] = dict(ratio=float(p[2][:-1]),
                             comp=float(p[3].split()[0]),
                             decomp=float(p[4].split()[0]))
    return res

# ---- CPU: single-thread (whole buffer) and multicore (1 block/core) --------
CODECS = {'LZ4': cramjam.lz4, 'Snappy': cramjam.snappy,
          'Zstd': cramjam.zstd, 'Deflate': cramjam.deflate}

def _best(fn):
    return min((lambda t=time.perf_counter(): (fn(), time.perf_counter()-t)[1])() for _ in range(ITERS))

def cpu_bench(data):
    n = len(data); out = {}
    bs = (n + NTHR - 1) // NTHR
    blocks = [data[i*bs:(i+1)*bs] for i in range(NTHR) if i*bs < n]
    for name, mod in CODECS.items():
        whole  = bytes(mod.compress(data))                       # for ratio + round-trip
        cblk   = [bytes(mod.compress(b)) for b in blocks]        # per-core blocks
        cN = _best(lambda: list(POOL.map(mod.compress,   blocks)))
        dN = _best(lambda: list(POOL.map(mod.decompress, cblk)))
        ok = bytes(mod.decompress(whole)) == data
        out[name] = dict(ratio=n/len(whole), ok=ok, cN=n/cN/1e9, dN=n/dN/1e9)
    return out

# ---- run + print -----------------------------------------------------------
data = open(FILE, 'rb').read()
gpu = gpu_results(FILE)
cpu = cpu_bench(data)

print(f"\nFile: {FILE}   {len(data)/1e6:.2f} MB   GPU=nvCOMP(64KB chunks)   CPU=cramjam {NTHR} cores\n")
print(f"{'':8s} |  {'ratio':^9s} |   {'COMPRESS GB/s':^21s}  |  {'DECOMPRESS GB/s':^21s}")
print(f"{'algo':8s} | {'CPU':>4s} {'GPU':>4s} | {str(NTHR)+'core':>7s} {'GPU':>7s} {'speedup':>8s} | {str(NTHR)+'core':>7s} {'GPU':>7s} {'speedup':>8s}")
print('-'*78)
for name in CODECS:
    c, g = cpu[name], gpu[name]
    print(f"{name:8s} | {c['ratio']:4.2f} {g['ratio']:4.2f} | "
          f"{c['cN']:7.2f} {g['comp']:7.1f} {g['comp']/c['cN']:7.1f}x | "
          f"{c['dN']:7.2f} {g['decomp']:7.1f} {g['decomp']/c['dN']:7.1f}x"
          + ('' if c['ok'] else '  [CPU MISMATCH]'))

print("\nGPU-only algorithms in nvCOMP (no standard CPU equivalent):",
      ", ".join(a for a in ('ANS','Bitcomp','Cascaded') if a in gpu))
print(f"speedup = GPU vs all-{NTHR}-cores CPU.  CPU ratio is whole-file (bigger window),")
print("so it edges out GPU's 64KB-chunked ratio slightly -- the price GPU pays for parallelism.")
