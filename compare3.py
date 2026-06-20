#!/usr/bin/env python3
"""Three-way whole-dataset comparison: 16-core CPU vs nvCOMP (GPU, every codec)
vs OpenZL-GPU, on the same per-column raw byte streams.

  CPU        : cramjam, NTHR cores (file split into one contiguous block/core, each
               a single GIL-releasing call), best-of-N wall-clock. Ratio = whole-col
               single-window compress.
  nvCOMP     : every HLIF codec, device-resident, CUDA-event timed (from bench_resident).
  OpenZL-GPU : every pipeline, device-resident, CUDA-event timed (from bench_resident).

Per (engine,codec) the result is aggregated across all columns the overall.py way:
ratio = sum(uncompressed) / sum(compressed bytes); throughput = sum(bytes)/sum(time).
GPU throughput is device-resident (data already on GPU, excludes PCIe); CPU is wall-clock.

Usage: python compare3.py ['<glob>']      # default binance/binance_cols/*.w*
"""
import sys, os, glob, time, subprocess, cramjam
from concurrent.futures import ThreadPoolExecutor

PATTERN = sys.argv[1] if len(sys.argv) > 1 else 'binance/binance_cols/*.w*'
FILES = sorted(glob.glob(PATTERN))
if not FILES: sys.exit(f"no files match {PATTERN}")
SIZES = {f: os.path.getsize(f) for f in FILES}
TOT = sum(SIZES.values())
NTHR = os.cpu_count() or 16
POOL = ThreadPoolExecutor(NTHR)
ITERS = 5

# ---- GPU: parse bench_resident (nvCOMP all codecs + OpenZL-GPU all pipelines) ----
def gpu_rows(f):
    W = f.split('.w')[-1]
    out = subprocess.check_output(['./bench_resident', f, W], text=True)
    rows = []
    for line in out.splitlines():
        p = [c.strip() for c in line.split('|')]
        if len(p) == 6 and p[2].endswith('x'):
            algo = p[1].split('/')[0]   # drop OpenZL width suffix (/8,/1) so a
            rows.append(dict(engine=p[0], algo=algo, ratio=float(p[2][:-1]),  # pipeline aggregates across columns
                             comp=float(p[3].split()[0]), decomp=float(p[4].split()[0]),
                             ok=(p[5] == 'OK')))
    return rows

# ---- CPU: cramjam, NTHR cores, per column ----------------------------------
CPU_CODECS = {'LZ4': cramjam.lz4, 'Snappy': cramjam.snappy,
              'Zstd': cramjam.zstd, 'Deflate': cramjam.deflate}
def _best(fn):
    t = 1e30
    for _ in range(ITERS):
        s = time.perf_counter(); fn(); t = min(t, time.perf_counter() - s)
    return t
def cpu_rows(f):
    data = open(f, 'rb').read(); n = len(data)
    bs = (n + NTHR - 1) // NTHR
    blocks = [data[i*bs:(i+1)*bs] for i in range(NTHR) if i*bs < n]
    rows = []
    for name, mod in CPU_CODECS.items():
        whole = bytes(mod.compress(data))
        cblk = [bytes(mod.compress(b)) for b in blocks]
        ct = _best(lambda: list(POOL.map(mod.compress, blocks)))
        dt = _best(lambda: list(POOL.map(mod.decompress, cblk)))
        ok = bytes(mod.decompress(whole)) == data
        rows.append(dict(engine='CPU', algo=name, ratio=n/len(whole),
                         comp=n/ct/1e9, decomp=n/dt/1e9, ok=ok))
    return rows

print(f"benchmarking {len(FILES)} columns ({TOT/1e6:.0f} MB) ...", file=sys.stderr)
GPU = {f: gpu_rows(f) for f in FILES}
CPU = {f: cpu_rows(f) for f in FILES}

# ---- aggregate one codec (a picker per file) across all columns -------------
def agg(pick):
    cbytes = ct = dt = 0.0; allok = True
    for f in FILES:
        n = SIZES[f]; r = pick(f)
        cbytes += n / r['ratio']
        if r['comp'] > 0: ct += (n/1e9)/r['comp']
        if r['decomp'] > 0: dt += (n/1e9)/r['decomp']
        allok = allok and r['ok']
    return TOT/cbytes, (TOT/1e9)/ct, (TOT/1e9)/dt, allok

def uniform(store, engine, algo):
    return lambda f: next(r for r in store[f] if r['engine']==engine and r['algo']==algo)
def bestpc(store, engine):
    return lambda f: max((r for r in store[f] if r['engine']==engine), key=lambda r: r['ratio'])

# ---- print -----------------------------------------------------------------
print(f"\nREAL data: {PATTERN}")
print(f"Whole dataset: {len(FILES)} columns, {TOT/1e6:.1f} MB uncompressed")
print(f"CPU = cramjam {NTHR} cores (wall-clock).  GPU = device-resident, CUDA-event timed (excl PCIe).\n")
hdr = f"{'engine':14s} {'codec':18s} | {'ratio':>6s} | {'compress':>11s} | {'decompress':>11s}"
print(hdr); print('-'*len(hdr))

def line(engine, codec, pick):
    r, c, d, ok = agg(pick)
    flag = '' if ok else '  [MISMATCH]'
    print(f"{engine:14s} {codec:18s} | {r:5.2f}x | {c:7.1f} GB/s | {d:7.1f} GB/s{flag}")

for a in CPU_CODECS:                       line(f'CPU ({NTHR}-core)', a, uniform(CPU,'CPU',a))
print('-'*len(hdr))
for a in ['LZ4','Snappy','GDeflate','Deflate','Zstd','ANS','Bitcomp']:
    line('nvCOMP (GPU)', a, uniform(GPU,'nvCOMP',a))
line('nvCOMP (GPU)', '[best per col]', bestpc(GPU,'nvCOMP'))
print('-'*len(hdr))
for r in GPU[FILES[0]]:
    if r['engine']=='OpenZL-GPU':
        algo=r['algo']; line('OpenZL-GPU', algo, uniform(GPU,'OpenZL-GPU',algo))
line('OpenZL-GPU', '[best per col]', bestpc(GPU,'OpenZL-GPU'))

# ---- head-to-head speedup on the 4 codecs all three share ------------------
print(f"\nGPU speedup vs {NTHR}-core CPU (codecs present on both sides):")
print(f"{'codec':10s} | {'ratio CPU/nvC':>14s} | {'compress':>20s} | {'decompress':>20s}")
print('-'*72)
for a in CPU_CODECS:
    cr,cc,cd,_ = agg(uniform(CPU,'CPU',a))
    gr,gc,gd,_ = agg(uniform(GPU,'nvCOMP',a))
    print(f"{a:10s} | {cr:5.2f} / {gr:5.2f}  | {cc:5.1f} -> {gc:6.1f} ({gc/cc:4.1f}x) | {cd:5.1f} -> {gd:6.1f} ({gd/cd:4.1f}x)")
