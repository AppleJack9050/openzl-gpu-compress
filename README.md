# openzl-gpu-compress

GPU columnar compression that pairs **OpenZL-style numeric transforms (running as CUDA
kernels)** with **nvCOMP's GPU entropy/LZ backends**, plus a lightweight runtime "trainer"
that picks the best transform→backend chain per column. It is device-resident (transforms
*and* entropy coding both run on the GPU) and round-trip verified.

This repo merges two things:

1. **`openzl_gpu/`** — the vendored OpenZL GPU prototype (transform + rANS kernels, Meta BSD).
2. **the benchmark engine + tooling** — `bench_trained_gpu.cu` (the "GPU-trained" engine) and
   the parquet extractors, aggregators, and CPU/nvCOMP comparison harness.

## What the engine does

A compression plan = **transforms** + an **entropy/LZ backend**. The engine:

- runs OpenZL-style transforms as GPU kernels: `delta`, `zigzag`, `transpose` (byte-plane),
  `bitpack` (range-pack analog), and a Thrust **dictionary/tokenize** — plus *composed*
  chains (`tokenize+transpose`, `delta+transpose`) that mirror the CPU OpenZL trainer's
  high-ratio numeric plans;
- feeds the transformed bytes to an **nvCOMP** backend (`Zstd`, `GDeflate`, `ANS`, `Bitcomp`);
- for each column, tries every chain × backend, verifies the round-trip, and selects with a
  **decompress-aware "knee"**: among chains within `knee×` the best ratio, take the highest
  ratio whose decompress is within 10% of the fastest. A `dp` (decompress-priority) preset
  widens the knee to trade a little ratio for much faster decode (text/byte columns are
  clamped so their ratio is never sacrificed).

> It is **OpenZL-*style*, not a port**: the transforms are reimplemented as GPU kernels and the
> entropy stage is nvCOMP (not OpenZL's own rANS/FSE). Frame formats are **not** interchangeable
> with upstream OpenZL.

## Headline results

Whole-dataset **compression ratio** on 10 real, diverse parquet datasets (16-core CPU `zstd`
via cramjam, vs nvCOMP best-per-column, vs this engine). GPU figures are device-resident
(GPU-compute throughput, PCIe excluded). Full numbers + throughput in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| domain / dataset | CPU 16-core | nvCOMP | **GPU-trained** | winner |
|---|--:|--:|--:|:--|
| Finance — BTC aggTrades | 7.14× | 6.36× | **16.21×** | engine |
| Transport — NYC taxi | 7.11× | 6.12× | **8.82×** | engine |
| Climate — ECMWF weather | 11.98× | 10.95× | **21.28×** | engine |
| Science — HIGGS physics | 2.94× | 2.34× | **3.89×** | engine |
| NLP — IMDB reviews | **2.72×** | 2.33× | 2.33× | CPU (free text) |
| Astronomy — Gaia catalog | 1.40× | 1.42× | **1.55×** | engine |
| Web/Ad-tech — Criteo | 6.56× | 5.76× | **9.51×** | engine |
| Network/Cyber — CIC-IDS2017 | 8.01× | 7.64× | **8.33×** | engine |
| Retail — Favorita sales | 13.24× | 11.73× | **29.87×** | engine |
| Equities — US stocks OHLCV | 4.09× | 3.47× | **4.29×** | engine |

**9-for-9 on numeric/structured columnar data** (the one loss is free text — the GPU has no
whole-column string-LZ). The margin scales with structure: huge on integer-id / low-cardinality
columns (Retail 29.87×, Finance 16.21×), thin where columns are near-random floats (Gaia 1.55×).
On decompress, the engine (and especially `dp`) is typically several× to ~10× the 16-core CPU.

## Layout

```
bench_trained_gpu.cu     the GPU-trained engine (transforms + nvCOMP, knee selection)
probe_opt.cu             optimization-headroom probe (chunk-size / backend sweep)
bench_resident.cu        device-resident nvCOMP vs OpenZL-GPU
nvcomp_bench.cu          raw nvCOMP, all codecs
openzl_vs_nvcomp.cu      end-to-end (incl PCIe) comparison
gpu_trained_overall.py   whole-dataset aggregator for the engine
compare3.py / overall.py CPU(cramjam) + nvCOMP (+ OpenZL-GPU) aggregators
extract_any.py           parquet -> raw typed column bytes (.w<width>)
extract_flat.py          like extract_any but flattens struct columns
make_*.py / *_cols        synthetic + real dataset builders
binance/                 real-exchange dataset builders (scripts only)
datasets/                diverse-dataset acquisition + benchmark runners
openzl_gpu/              VENDORED OpenZL GPU prototype (kernels + tests + LICENSE)
docs/BENCHMARKS.md       full results writeup
```

## Build

**Prerequisites**
- CUDA toolkit ≥ 12.8 with `nvcc` (CUB ships with the toolkit).
- An NVIDIA GPU; default arch is `sm_120` (RTX 5090 / Blackwell). Override e.g. `make ARCH=sm_90`.
- **nvCOMP** 5.x installed as a system library (headers `/usr/include/nvcomp`, `libnvcomp.so`).
  Override `NVCOMP_INC` / `NVCOMP_LIB` for a custom install.
- Python (for tooling): `pip install -r requirements.txt`.

```bash
make                 # builds bench_trained_gpu, probe_opt, nvcomp_bench, bench_resident, openzl_vs_nvcomp
make bench_trained_gpu
make ozl             # build + run the vendored prototype's own correctness harness
```

## Quickstart

```bash
# 1) build
make bench_trained_gpu

# 2) get + extract a dataset (downloads real parquet, extracts raw typed columns)
bash datasets/get_more5.sh            # astro/adtech/cyber/retail/equity -> datasets/<name>_cols/

# 3) run the engine on one column: <file> <element-width-bytes> [knee|dp]
./bench_trained_gpu datasets/equity_cols/close.w8 8        # balanced (knee=0.90)
./bench_trained_gpu datasets/equity_cols/close.w8 8 dp     # decompress-priority

# 4) whole-dataset aggregate (per-column best chain, summed)
python gpu_trained_overall.py "datasets/equity_cols/*.w*" 0.90
python gpu_trained_overall.py "datasets/equity_cols/*.w*" dp

# 5) head-to-head vs 16-core CPU + nvCOMP
python compare3.py "datasets/equity_cols/*.w*"
```

Datasets, extracted columns, compiled binaries, and result logs are gitignored — regenerate
them with the scripts.

## Throughput caveat

GPU throughputs are **device-resident**: data already on the GPU, CUDA-event timed, **PCIe
transfer excluded**. That's the right metric when columns are produced/consumed on-device
(GPU-analytics / GPU-database pipelines). If your data must cross PCIe per call, the realistic
ceiling is bus bandwidth, not these compute numbers.

## License & attribution

`openzl_gpu/` is the OpenZL GPU prototype, © Meta Platforms, under the BSD license in
[openzl_gpu/LICENSE](openzl_gpu/LICENSE). The benchmark/engine code in this repo builds on it.
OpenZL: https://github.com/facebook/openzl
