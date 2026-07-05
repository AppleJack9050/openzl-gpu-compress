#!/usr/bin/env python3
"""4-engine whole-dataset compression comparison on raw typed columns.

Engines (all aggregated the overall.py way: ratio = sum(uncompressed)/sum(compressed
bytes); throughput = sum(bytes)/sum(per-column time)):

  1. CPU 16-core Zstd      cramjam zstd, NTHR cores, best-of-N wall-clock. Ratio is the
                           whole-column single-window compress.
  2. nvCOMP GPU Zstd       nvCOMP HLIF Zstd, device-resident, CUDA-event timed (from
                           bench_resident); excludes PCIe.
  3. OpenZL-GPU no-train   the FIXED OpenZL GPU prototype (hand-written delta/zigzag/
                           transpose/bitpack/rANS pipelines, NO trainer) -- best round-trip
                           pipeline per column (from bench_resident).
  4. OpenZL-GPU trained    the GPU-"trained" engine (bench_trained_gpu): OpenZL transform
                           kernels -> nvCOMP backend, greedily picks the best chain x
                           backend per column with the decompress-aware knee.

Usage: bench4.py '<glob>' [knee=0.90]
"""
import sys, os, glob, time, subprocess, signal, re, cramjam
from concurrent.futures import ThreadPoolExecutor

NTHR = os.cpu_count() or 16
POOL = ThreadPoolExecutor(NTHR)
ITERS = 5
GPU_TIMEOUT = int(os.environ.get('GPU_TIMEOUT', '90'))   # per-column wall cap (s)
GPU_RETRIES = 1                                           # retry once on a (transient) hang
ENGINES = ["CPU 16-core Zstd", "nvCOMP GPU Zstd", "OpenZL-GPU no-train", "OpenZL-GPU trained"]


def _best(fn):
    t = 1e30
    for _ in range(ITERS):
        s = time.perf_counter(); fn(); t = min(t, time.perf_counter() - s)
    return t


def run_gpu(cmd):
    """Run a GPU benchmark binary with a wall-clock cap. On timeout, hard-kill the whole
    process group (CUDA children can spin-wait under WSL2) and retry once; return None if
    it never finishes in time."""
    for _ in range(GPU_RETRIES + 1):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, start_new_session=True)
        try:
            out, _ = p.communicate(timeout=GPU_TIMEOUT)
            if p.returncode == 0:
                return out
        except subprocess.TimeoutExpired:
            try: os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except ProcessLookupError: pass
            p.communicate()
    return None


# ---- engine 1: CPU 16-core Zstd (cramjam) ----------------------------------
def cpu_zstd(f):
    data = open(f, 'rb').read(); n = len(data)
    bs = (n + NTHR - 1) // NTHR
    blocks = [data[i*bs:(i+1)*bs] for i in range(NTHR) if i*bs < n]
    whole = bytes(cramjam.zstd.compress(data))
    cblk = [bytes(cramjam.zstd.compress(b)) for b in blocks]
    ct = _best(lambda: list(POOL.map(cramjam.zstd.compress, blocks)))
    dt = _best(lambda: list(POOL.map(cramjam.zstd.decompress, cblk)))
    ok = bytes(cramjam.zstd.decompress(whole)) == data
    return dict(ratio=n/len(whole), comp=n/ct/1e9, decomp=n/dt/1e9, ok=ok)


# ---- engines 2 & 3: bench_resident (nvCOMP Zstd + fixed OpenZL-GPU best) ----
def gpu_resident(f):
    W = f.split('.w')[-1]
    out = run_gpu(['./bench_resident', f, W])
    if out is None:
        return None, None
    nv = ozl = None
    for line in out.splitlines():
        p = [c.strip() for c in line.split('|')]
        if len(p) == 6 and p[2].endswith('x'):
            eng, algo = p[0], p[1].split('/')[0]
            r = dict(ratio=float(p[2][:-1]), comp=float(p[3].split()[0]),
                     decomp=float(p[4].split()[0]), ok=(p[5] == 'OK'))
            if eng == 'nvCOMP' and algo == 'Zstd':
                nv = r
            elif eng == 'OpenZL-GPU' and r['ok'] and (ozl is None or r['ratio'] > ozl['ratio']):
                ozl = r
    return nv, ozl


# ---- engine 4: bench_trained_gpu (GPU-trained, best chain per column) -------
def gpu_trained(f, knee):
    W = f.split('.w')[-1]
    out = run_gpu(['./bench_trained_gpu', f, W, knee])
    if out is None:
        return None
    m = re.search(r'BEST GPU-trained: .+? -> nvCOMP \S+\s+=\s+([\d.]+)x\s+@\s+([\d.]+) / ([\d.]+) GB/s', out)
    if not m:
        return None
    return dict(ratio=float(m[1]), comp=float(m[2]), decomp=float(m[3]), ok=True)


def run(pattern, knee='0.90'):
    """Benchmark all 4 engines on the columns matching `pattern`.
    A column on which ANY engine fails/times out is dropped from ALL engines (kept
    apples-to-apples) and reported. Returns {engine: dict(ratio, comp, decomp, ok,
    cbytes)} plus 'tot', 'ncols', 'dropped'."""
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no files match {pattern}")
    sizes = {f: os.path.getsize(f) for f in files}
    per = {e: {} for e in ENGINES}
    dropped = []
    for f in files:
        cpu = cpu_zstd(f)
        nv, ozl = gpu_resident(f)
        tr = gpu_trained(f, knee)
        if None in (cpu, nv, ozl, tr):
            miss = [n for n, v in [('CPU', cpu), ('nvCOMP', nv), ('OZL-no-train', ozl),
                                   ('OZL-trained', tr)] if v is None]
            dropped.append((f, sizes[f], miss))
            print(f"  !! DROPPED {os.path.basename(f)} ({sizes[f]/1e6:.1f} MB) "
                  f"-- failed/timed out: {','.join(miss)}", file=sys.stderr, flush=True)
            continue
        per["CPU 16-core Zstd"][f] = cpu
        per["nvCOMP GPU Zstd"][f] = nv
        per["OpenZL-GPU no-train"][f] = ozl
        per["OpenZL-GPU trained"][f] = tr

    good = [f for f in files if f in per["CPU 16-core Zstd"]]
    tot = sum(sizes[f] for f in good)

    def agg(store):
        cbytes = ct = dt = 0.0; allok = True
        for f in good:
            n = sizes[f]; r = store[f]
            cbytes += n / r['ratio']
            if r['comp'] > 0: ct += (n/1e9)/r['comp']
            if r['decomp'] > 0: dt += (n/1e9)/r['decomp']
            allok = allok and r['ok']
        return dict(ratio=tot/cbytes if cbytes else 0, comp=(tot/1e9)/ct if ct else 0,
                    decomp=(tot/1e9)/dt if dt else 0, ok=allok, cbytes=cbytes)

    res = {e: agg(per[e]) for e in ENGINES}
    res['tot'] = tot; res['ncols'] = len(good); res['dropped'] = dropped
    return res


def print_table(pattern, res):
    print(f"\nDataset: {pattern}")
    gpu_clock = ("END-TO-END host->host wall-clock, incl PCIe (same measure as CPU)"
                 if os.environ.get('E2E') else "device-resident, CUDA-event timed (excl PCIe)")
    print(f"{res['ncols']} columns, {res['tot']/1e6:.1f} MB raw uncompressed.  "
          f"CPU = cramjam {NTHR}-core (wall-clock); GPU = {gpu_clock}.")
    hdr = f"{'engine':24s} | {'ratio':>7s} | {'comp MB/s':>9s} | {'decomp MB/s':>11s} | {'compressed':>10s}"
    print('\n' + hdr); print('-'*len(hdr))
    for e in ENGINES:
        r = res[e]; flag = '' if r['ok'] else '  [MISMATCH]'
        print(f"{e:24s} | {r['ratio']:6.2f}x | {r['comp']*1000:9.0f} | {r['decomp']*1000:11.0f} | {r['cbytes']/1e6:7.1f} MB{flag}")
    if res['dropped']:
        mb = sum(s for _, s, _ in res['dropped'])/1e6
        print(f"  (dropped {len(res['dropped'])} column(s), {mb:.1f} MB, where an engine "
              f"failed/timed out: {', '.join(os.path.basename(f) for f, _, _ in res['dropped'])})")


if __name__ == '__main__':
    pat = sys.argv[1] if len(sys.argv) > 1 else 'binance/binance_cols/*.w*'
    knee = sys.argv[2] if len(sys.argv) > 2 else '0.90'
    print(f"benchmarking {pat} ...", file=sys.stderr)
    print_table(pat, run(pat, knee))
