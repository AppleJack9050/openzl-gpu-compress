#!/usr/bin/env python3
"""Run the 4-engine comparison (bench4.run) across the 5 diverse parquet datasets and
print per-dataset tables plus a final cross-dataset ratio + throughput matrix.

  Engines: CPU 16-core Zstd | nvCOMP GPU Zstd | OpenZL-GPU no-train | OpenZL-GPU trained

Usage: bench4_all.py [knee=0.90] [cols_suffix='']
  cols_suffix selects the column set datasets/<name>_cols<suffix>/ (e.g. '100' for ~100MB).
"""
import sys
from bench4 import run, print_table, ENGINES

KNEE = sys.argv[1] if len(sys.argv) > 1 else '0.90'
SUF = sys.argv[2] if len(sys.argv) > 2 else ''

DATASETS = [
    ("Astronomy  (Gaia)",        f"datasets/astro_cols{SUF}/*.w*"),
    ("Ad-tech    (Criteo)",      f"datasets/adtech_cols{SUF}/*.w*"),
    ("Cyber      (CIC-IDS2017)", f"datasets/cyber_cols{SUF}/*.w*"),
    ("Equities   (Stocks)",      f"datasets/equity_cols{SUF}/*.w*"),
    ("Retail     (Favorita)",    f"datasets/retail_cols{SUF}/*.w*"),
]

results = []
for name, glob_ in DATASETS:
    print(f"\n{'='*78}\n### {name}   [{glob_}]\n{'='*78}", flush=True)
    res = run(glob_, KNEE)
    print_table(glob_, res)
    results.append((name, res))

# ---- final cross-dataset matrices ------------------------------------------
short = {"CPU 16-core Zstd": "CPU zstd", "nvCOMP GPU Zstd": "nvCOMP zstd",
         "OpenZL-GPU no-train": "OZL-GPU no-train", "OpenZL-GPU trained": "OZL-GPU trained"}

print(f"\n\n{'#'*86}\n# FINAL SUMMARY  (knee={KNEE})   ratio = uncompressed / compressed bytes\n{'#'*86}")

print("\nCOMPRESSION RATIO (higher = smaller output):")
hdr = f"{'dataset':26s} " + " ".join(f"{short[e]:>17s}" for e in ENGINES)
print(hdr); print('-'*len(hdr))
for name, res in results:
    row = f"{name:26s} " + " ".join(f"{res[e]['ratio']:16.2f}x" for e in ENGINES)
    print(row)

print("\nDECOMPRESS THROUGHPUT MB/s (GPU device-resident; CPU 16-core wall-clock):")
print(hdr); print('-'*len(hdr))
for name, res in results:
    row = f"{name:26s} " + " ".join(f"{res[e]['decomp']*1000:16.0f} " for e in ENGINES)
    print(row)

print("\nCOMPRESS THROUGHPUT MB/s:")
print(hdr); print('-'*len(hdr))
for name, res in results:
    row = f"{name:26s} " + " ".join(f"{res[e]['comp']*1000:16.0f} " for e in ENGINES)
    print(row)

# ---- per-engine geomean ratio across the 5 datasets ------------------------
def geomean(xs):
    p = 1.0
    for x in xs: p *= x
    return p ** (1.0/len(xs))

print("\nGEOMEAN ratio across the 5 datasets:")
for e in ENGINES:
    g = geomean([res[e]['ratio'] for _, res in results])
    print(f"  {short[e]:18s} {g:6.2f}x")
print("\nALLDONE")
