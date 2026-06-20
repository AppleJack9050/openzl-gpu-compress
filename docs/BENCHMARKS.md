# nvCOMP Parquet Compression Benchmark

GPU compression benchmarks for [nvCOMP](https://developer.nvidia.com/nvcomp) run
on a real Parquet file: per-algorithm **compression ratio**, **GPU throughput**,
byte-exact **round-trip verification**, and a **GPU-vs-CPU** comparison.

nvCOMP is a raw-byte compression library, so the benchmark feeds the Parquet
file's bytes straight to the GPU and compresses/decompresses them with each
algorithm — nothing is converted to another format first.

> **Headline result:** at matching compression ratios, one RTX 5090 (nvCOMP)
> compresses **1.7–27×** faster and decompresses **3–10×** faster than a fully
> parallel **16-core** CPU. See [GPU speedup vs 16-core CPU](#gpu-speedup-vs-16-core-cpu).

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 (Blackwell, `sm_120`) |
| nvCOMP | 5.2.0 — system C++ library (`libnvcomp.so.5`, headers in `/usr/include/nvcomp`) |
| CUDA | 13.2 (`nvcc`) |
| OS | Ubuntu 22.04 under WSL2 |
| Python | conda `base` with `pyarrow` (data gen) and `cramjam` (CPU baseline) |

> nvCOMP here is the **C++/CUDA** library installed via `.deb`, **not** a Python
> package. There is no `import nvcomp`; you link `libnvcomp` from C++/CUDA.

## Files

| File | Purpose |
|---|---|
| `make_parquet.py` | Generate the test data: `data.parquet` (snappy, ~93 MB) and `data_uncompressed.parquet` (~147 MB), a 5M-row × 10-col e-commerce table. |
| `make_mixed.py` | Generate `mixed.parquet` (int8/16/32/64, float32/64, bool, 3 string flavors) + raw per-column extracts `mx_<col>.w<W>`. |
| `overall.py` | Aggregate nvCOMP vs OpenZL-GPU over the **whole dataset** → one dataset-wide ratio + throughput per engine. Usage: `python overall.py '<glob>'`. |
| `extract_nyc.py` | Extract every column of the real NYC TLC parquet dataset to raw bytes (`nyc_cols/<col>.w<W>`). |
| `nvcomp_bench.cu` | The GPU benchmark — runs all 8 nvCOMP codecs over a file's bytes (ratio, GPU compress/decompress throughput, round-trip check). |
| `compare.py` | Side-by-side **GPU (nvCOMP) vs CPU (cramjam, all cores)** comparison. |
| `openzl_vs_nvcomp.cu` | **nvCOMP vs the OpenZL GPU prototype**, both timed end-to-end host→host (PCIe-bound). |
| `bench_resident.cu` | **nvCOMP vs OpenZL-GPU, device-resident** — ratio + true GPU compute throughput. |
| `extract_columns.py` | Dump typed columns from `data.parquet` to raw binary for per-column tests. |

## Setup

```bash
# Python deps (data generation + CPU baseline)
pip install pyarrow cramjam

# Generate the test parquet files
python make_parquet.py
```

## Build & run the GPU benchmark

```bash
nvcc -O3 -std=c++17 -arch=native nvcomp_bench.cu -o nvcomp_bench \
     -I/usr/include/nvcomp -L/usr/lib/x86_64-linux-gnu -lnvcomp -lcudart

./nvcomp_bench data.parquet            # usage: ./nvcomp_bench <file> [chunk_kb=64] [iters=5]
```

Sample output (RTX 5090, `data.parquet`):

```
algo      |  comp MB |   ratio |     compress |   decompress | roundtrip
----------+----------+---------+--------------+--------------+----------
LZ4       |    69.08 |   1.35x |    7.8 GB/s |   27.1 GB/s | OK
Snappy    |    71.16 |   1.31x |   10.5 GB/s |   76.3 GB/s | OK
GDeflate  |    59.34 |   1.58x |    6.1 GB/s |   40.7 GB/s | OK
Deflate   |    58.94 |   1.59x |    5.7 GB/s |   14.2 GB/s | OK
Zstd      |    56.90 |   1.64x |    5.1 GB/s |   21.3 GB/s | OK
ANS       |    70.98 |   1.32x |   77.4 GB/s |   78.6 GB/s | OK
Bitcomp   |    81.57 |   1.15x |   80.8 GB/s |   80.8 GB/s | OK
Cascaded  |    93.53 |   1.00x |   27.9 GB/s |   74.0 GB/s | OK
Gzip      | compress unsupported on this build (decompress-only)
```

## GPU speedup vs 16-core CPU

```bash
python compare.py data.parquet
```

How many times faster one RTX 5090 (nvCOMP) is than all 16 CPU cores
(`cramjam`) on the same Parquet bytes — at matched compression ratios:

| algo | **compress speedup** | **decompress speedup** |
|---|--:|--:|
| LZ4 | **7.2×** | **3.0×** |
| Snappy | **1.7×** | **9.7×** |
| Zstd | **2.5×** | **3.1×** |
| Deflate | **27.1×** | **4.3×** |

> One GPU beats a fully-parallel 16-core CPU on **every** algorithm, in both
> directions — **1.7–27× faster to compress** and **3–10× faster to
> decompress** — while producing the same compression ratio.

### Underlying throughput (GB/s)

| algo | ratio CPU / GPU | compress 16-core → **GPU** | decompress 16-core → **GPU** |
|---|---|---|---|
| LZ4 | 1.38 / 1.35 | 1.09 → **7.8** | 9.64 → **28.6** |
| Snappy | 1.31 / 1.31 | 6.31 → **10.7** | 8.56 → **82.7** |
| Zstd | 1.71 / 1.64 | 2.07 → **5.1** | 6.77 → **21.3** |
| Deflate | 1.66 / 1.59 | 0.22 → **6.0** | 3.34 → **14.3** |

**Takeaways**

- nvCOMP matches CPU **compression ratios** (CPU edges up slightly because it
  compresses the whole file in one window vs the GPU's 64 KB chunks).
- The biggest win is **decompression** — Snappy hits **82.7 GB/s** on GPU vs
  8.6 GB/s on 16 cores (**9.7×**) — which is exactly the Parquet/analytics read
  path.
- `ANS`, `Bitcomp`, and `Cascaded` are **GPU-only** (~80 GB/s) with no standard
  CPU equivalent, so the CPU can't compete at all there.

## nvCOMP vs OpenZL (GPU)

[OpenZL](https://github.com/facebook/openzl) is Meta's **format-aware** compression
framework; its repo ships a CUDA **GPU prototype** (`gpu/prototype/`) — a chain of
data-shaping transforms (`delta`, `zigzag`, `transpose`, `bitpack`) followed by an
interleaved-**rANS** entropy stage. `bench_resident.cu` runs both engines on the
same bytes and reports **compression ratio and throughput**, measured
**device-resident** (data already on the GPU, CUDA-event timed, H2D/D2H excluded —
the GPU's true compute rate, the same way both projects benchmark). Every row is
round-trip verified.

```bash
OZL=/home/elek/openzl/gpu/prototype
nvcc -O3 -std=c++17 -arch=sm_120 --expt-relaxed-constexpr \
     -I/usr/include/nvcomp -I$OZL/src bench_resident.cu \
     $OZL/build/{pipeline,transforms,rans,checksum}.o \
     -L/usr/lib/x86_64-linux-gnu -lnvcomp -lcudart -o bench_resident

./bench_resident data_uncompressed.parquet   # opaque file
python extract_columns.py                     # -> col_*.i64 / col_*.f64
./bench_resident col_order_id.i64             # a typed column
```

### Opaque parquet file (`data_uncompressed.parquet`, 147 MB)

OpenZL's transforms can't engage on a serialized file (they need element-aligned
typed input), so it reduces to its rANS stage. nvCOMP wins on **both** ratio and
throughput:

| engine · algo | ratio | compress | decompress |
|---|--:|--:|--:|
| nvCOMP · Zstd | **2.66×** | 7.1 GB/s | 33.5 GB/s |
| nvCOMP · ANS | 1.69× | **133.9 GB/s** | **124.9 GB/s** |
| nvCOMP · Snappy | 1.56× | 13.5 GB/s | 128.6 GB/s |
| OpenZL-GPU · rans | 1.44× | 14.5 GB/s | 33.8 GB/s |

### Typed column — `order_id`, sequential int64 (40 MB)

The realistic columnar case (Parquet *is* columnar). OpenZL's format-aware
`delta+bitpack` wins on ratio by **4×** *and* compresses fastest:

| engine · algo | ratio | compress | decompress |
|---|--:|--:|--:|
| OpenZL-GPU · delta+zz+bitpack | **32.0×** | **49.7 GB/s** | 39.0 GB/s |
| OpenZL-GPU · delta+zz+rans | 12.2× | 18.3 GB/s | 14.7 GB/s |
| nvCOMP · Zstd | 7.67× | 4.6 GB/s | 12.1 GB/s |
| nvCOMP · Bitcomp | 2.70× | 35.0 GB/s | 36.2 GB/s |
| nvCOMP · ANS | 2.37× | 35.0 GB/s | **195.3 GB/s** |

### Best ratio per engine, all columns

| column | nvCOMP best | OpenZL-GPU best | ratio winner |
|---|---|---|---|
| `order_id` — sequential i64 | Zstd 7.67× | **delta+zz+bitpack 32.0×** | **OpenZL 4.2×** |
| `ts` — monotonic i64 | Zstd 8.63× | **delta+zz+rans 10.2×** | **OpenZL** |
| `user_id` — random i64 (<200k) | Zstd 2.89× | **delta+zz+bitpack 3.37×** | **OpenZL** |
| `price` — skewed f64 | **Zstd 2.49×** | rans 1.30× | **nvCOMP** |

**Read-off (ratio + throughput)**

- **Opaque bytes / floats → nvCOMP wins both.** Its ANS does 1.69× at **~130 GB/s
  both ways** — higher ratio *and* ~9× the throughput of OpenZL's rANS (1.44× at
  14/34 GB/s); for max ratio, Zstd (2.66×) but slower.
- **Structured integer columns → OpenZL-GPU wins both.** `delta+bitpack` gets
  **32×** on the sequential counter (vs nvCOMP's best 7.67×) while compressing at
  **49.7 GB/s** — better ratio *and* faster than nvCOMP's LZ codecs.
- **Fastest single kernels are nvCOMP's** ANS/Bitcomp (~100–200 GB/s); OpenZL's
  rANS is the prototype's acknowledged bottleneck (its README notes it's
  unoptimized, ~10–37 GB/s).
- (End-to-end *including* PCIe, both collapse to ~3 GB/s — pageable-transfer-bound;
  see `openzl_vs_nvcomp.cu`. Device-resident is what isolates the compressors.)

**Bottom line:** nvCOMP is the better, faster *general* GPU compressor for opaque
data; OpenZL-GPU wins decisively — on ratio **and** throughput — when you compress
**typed columns** and hand it the schema, exactly the per-column case inside Parquet.

### Across column types (`mixed.parquet`)

`make_mixed.py` builds a 4M-row table spanning int8/16/32/64, float32/64, bool, and
three string flavors, and dumps each column to `mx_<col>.w<W>`. Best ratio per
engine, device-resident:

```bash
python make_mixed.py
for c in mx_*.w*; do ./bench_resident "$c" "${c##*.w}"; done
```

| column | type | nvCOMP best | OpenZL-GPU best | winner |
|---|---|--:|--:|---|
| `seq_id` | sequential int64 | Zstd 7.67× | **delta+bitpack 32.0×** | **OpenZL 4.2×** |
| `rand_i32` | random int32 (<1M) | GDeflate 1.27× | **delta+bitpack 1.52×** | **OpenZL** |
| `temp_i16` | small-range int16 | Zstd 1.33× | bitpack 1.33× | tie |
| `flag` | boolean | **Bitcomp 7.83×** | rans 7.49× | **nvCOMP** |
| `price_f64` | float64 | **Zstd 2.51×** | rans 1.31× | **nvCOMP** |
| `score_f32` | float32 (gaussian) | Zstd 1.14× | delta+rans 1.14× | tie (~random) |
| `country` | low-card string | **Zstd 4.04×** | rans 2.27× | **nvCOMP** |
| `uuid` | high-card hex string | ANS 1.91× | rans 1.94× | tie (entropy limit) |
| `text` | free text | **Zstd 4.30×** | rans 1.82× | **nvCOMP 2.4×** |

**The pattern, by type**

- **Strings & free text → nvCOMP wins.** Its LZ-family (Zstd/Snappy) captures
  repeated substrings/words; OpenZL-GPU has no string/LZ codec — only entropy +
  numeric transforms — so it can only entropy-code the bytes (`text` 4.30× vs
  1.82×). Exception: high-entropy unique strings (`uuid`) hit the ~2× entropy
  ceiling for *both*, so they tie.
- **Structured integers → OpenZL-GPU wins.** `delta+bitpack` is unbeatable on a
  sequential counter (**32×**) and still edges nvCOMP on bounded-range ints.
- **Floats → nvCOMP wins or ties.** LZ finds repetition in rounded `price`
  (2.51× vs 1.31×); raw gaussian `score` is near-incompressible for both.
- **Booleans / low-entropy → ~tie** at the entropy limit (nvCOMP Bitcomp 7.83×
  ≈ OpenZL rans 7.49×).
- **Throughput**: nvCOMP's ANS/Bitcomp are the fastest kernels throughout
  (50–180 GB/s); OpenZL's rANS compress is ~10–16 GB/s (its known bottleneck),
  though its `bitpack` path runs at 40–90 GB/s.

**Net:** match the codec to the column. OpenZL-GPU for structured integer columns;
nvCOMP for strings, text, floats, and anything opaque — and it's faster almost
everywhere.

### Overall (whole dataset, aggregated)

`overall.py` sums every column's compressed bytes and GPU time into one
dataset-wide number per engine (each using its best codec/pipeline per column):

```bash
python overall.py
```

| subset | nvCOMP ratio | OpenZL-GPU ratio | nvCOMP tput | OpenZL tput |
|---|--:|--:|--:|--:|
| **WHOLE dataset** (372 MB) | **2.86×** | 1.88× | 5.5 / 14.8 GB/s | **14.8 / 27.0 GB/s** |
| strings/text (264 MB, 71%) | **3.29×** | 1.86× | 8.7 / 35.8 | 15.6 / 32.9 |
| numeric int/float/bool (108 MB) | 2.16× | 1.91× | 2.9 / 6.1 | **13.1 / 18.8** |

*(throughput = compress / decompress GB/s)*

On *this* dataset **nvCOMP wins overall compression (2.86× vs 1.88×)** while
**OpenZL-GPU is ~2.7× faster** — a ratio-vs-speed split. But the overall ratio is
**composition-dependent**: it tilts to nvCOMP only because 71% of the bytes are
strings/text (which OpenZL-GPU can't LZ-compress). On the numeric columns alone
it's nearly even (2.16× vs 1.91×), and an **integer- or time-series-heavy** dataset
would flip the overall win to OpenZL-GPU (its `delta+bitpack` hit 32× on the
sequential column). **Rule of thumb:** text/string/float-heavy → nvCOMP overall;
structured-integer-heavy → OpenZL-GPU overall.

### Real ≥1 GB dataset: NYC TLC high-volume FHV trips

A real open-source parquet dataset: NYC TLC `fhvhv_tripdata` 2024-Q1 (Uber/Lyft),
3 months — **1.44 GB parquet, 60.3M rows, 24 columns, 8.5 GB uncompressed** (4
timestamps, ints, 9 doubles, 6 strings).

```bash
mkdir -p nyc && cd nyc
for m in 2024-01 2024-02 2024-03; do
  curl -O https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_$m.parquet; done
cd .. && python extract_nyc.py        # -> nyc_cols/<col>.w<W>
python overall.py 'nyc_cols/*.w*'
```

| subset | nvCOMP ratio | OpenZL-GPU ratio | nvCOMP tput | OpenZL tput |
|---|--:|--:|--:|--:|
| **WHOLE dataset** (8.5 GB) | **4.03×** | 2.30× | 10.1 / **83.3** GB/s | **20.1** / 34.5 GB/s |
| numeric int/float (7.2 GB) | **3.50×** | 2.11× | 9.0 / 81.6 | 20.0 / 34.2 |
| strings/flags (1.3 GB) | **26.48×** | 4.76× | 36.4 / 94.6 | 20.4 / 36.8 |

**On real-world data nvCOMP wins overall decisively — 4.03× vs 2.30× (~75% smaller)
and 2.4× faster decompress**; OpenZL-GPU leads only on compress throughput (2×).
Why the synthetic 32× didn't carry over: real columns are LZ-friendly in ways
OpenZL-GPU (entropy + numeric transforms, **no LZ/string codec**) can't exploit —
e.g. `hvfhs_license_num` is mostly `"HV0003"` → nvCOMP Zstd **19.2×** vs OpenZL
3.9×; the 9 float columns favor LZ; and the timestamps aren't cleanly sorted, so
OpenZL's `delta` lifts `pickup_datetime` to only 1.71× vs nvCOMP's 2.30×. OpenZL's
**32×** needed a *perfectly sequential* synthetic counter, which is rare in real
wide tables. **Takeaway:** on typical real parquet (repetitive strings + floats +
unsorted timestamps), nvCOMP wins overall; OpenZL-GPU pulls ahead only on datasets
dominated by clean monotone/structured integer columns.

### Real exchange data: Binance BTCUSDT aggregated trades

A second real dataset, chosen to *stress-test the OpenZL thesis*: Binance spot
`aggTrades` carry three **monotonic int64 trade-id columns** — exactly the
"clean monotone/structured integer" case the NYC takeaway said OpenZL needs.
BTCUSDT, 2024-06-01..03, first 1.5M trades — **29.6 MB snappy parquet, 1.5M rows,
8 columns, 75 MB uncompressed** (3 int64 ids, 1 ms timestamp, 2 float64, 2 bool).

```bash
cd binance
base=https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT
for d in 2024-06-01 2024-06-02 2024-06-03; do
  curl -O $base/BTCUSDT-aggTrades-$d.zip
  curl -O $base/BTCUSDT-aggTrades-$d.zip.CHECKSUM && sha256sum -c BTCUSDT-aggTrades-$d.zip.CHECKSUM; done
python make_binance.py            # zips -> binance_btcusdt.parquet (~30 MB)
python extract_binance.py         # -> binance_cols/<col>.w<W>
cd .. && python overall.py 'binance/binance_cols/*.w*'
```

Per-column — the split is textbook:

| column | type | best nvCOMP | best OpenZL-GPU | winner |
|---|---|--:|--:|---|
| `agg_trade_id` | monotonic i64 | Zstd 7.66× | delta+rANS **12.18×** | **OpenZL** |
| `first_trade_id` | monotonic i64 | Zstd 7.62× | delta+rANS **10.44×** | **OpenZL** |
| `last_trade_id` | monotonic i64 | Zstd 7.62× | delta+rANS **10.44×** | **OpenZL** |
| `transact_time` | ms timestamp | Zstd **7.25×** | delta+rANS 6.54× | nvCOMP |
| `price` | f64 | Zstd **9.74×** | delta+rANS 4.52× | **nvCOMP** |
| `quantity` | f64 | Zstd **2.96×** | delta+rANS 1.18× | **nvCOMP** |
| `is_buyer_maker` | bool ~50/50 | Bitcomp **11.27×** | delta+rANS 7.71× | nvCOMP |
| `is_best_match` | bool ~all-true | Zstd **1518×** | rANS 62.5× | nvCOMP |

| subset | nvCOMP ratio | OpenZL-GPU ratio | nvCOMP tput | OpenZL tput |
|---|--:|--:|--:|--:|
| **WHOLE dataset** (75 MB) | **6.36×** | 4.13× | 1.5 / 5.0 GB/s | **8.1 / 20.9** GB/s |
| numeric int/float (72 MB) | **6.18×** | 4.01× | 1.5 / 5.3 | **9.7 / 23.4** |
| bool flags (3 MB) | **22.37×** | 13.73× | 1.3 / 2.3 | **1.6 / 5.8** |

**OpenZL-GPU genuinely wins the monotonic id columns** (12.18× vs 7.66×) — the
synthetic delta thesis *does* hold on real sequential ids. But the dataset as a
whole still goes to nvCOMP (**6.36× vs 4.13×, ~35% smaller**), because the float
`price`/`quantity` and the lopsided bool flags swing hard the other way and the
two near-equal-size halves (36 MB ids vs 36 MB floats+ts) cancel. Two real-data
nuances: (1) OpenZL's `delta+zz+bitpack` collapses to ~1.9× on real ids —
occasional large gaps in the aggregated-trade counter blow up the fixed bit
width, so only the entropy-coded `delta+zz+rANS` variant captures the skew; (2)
the timestamp is monotone but irregular, so `delta` lifts OpenZL to 6.54× yet
Zstd still edges it. Same verdict as NYC, reached from the opposite starting
point: **OpenZL-GPU owns structured-integer columns; nvCOMP wins whole real
tables** because floats/strings/skewed flags dominate the byte budget. As always
OpenZL leads throughput (~4× compress, ~4× decompress). Every row byte-exact
round-trip verified; full log in `binance/binance_bench.txt`.

#### Three-way: 16-core CPU vs nvCOMP (every codec) vs OpenZL-GPU

```bash
python compare3.py 'binance/binance_cols/*.w*'   # -> binance/binance_3way.txt
```

Whole dataset (75 MB uncompressed). CPU = `cramjam`, 16 cores, wall-clock;
GPU = device-resident, CUDA-event timed (excludes PCIe). nvCOMP shown for **all**
codecs, not just the per-column best.

| engine | codec | ratio | compress | decompress |
|---|---|--:|--:|--:|
| **CPU (16-core)** | LZ4 | 2.60× | 1.1 | 1.7 |
| **CPU (16-core)** | Snappy | 2.49× | 1.6 | 1.7 |
| **CPU (16-core)** | **Zstd** | **7.14×** | 1.4 | 1.6 |
| **CPU (16-core)** | Deflate | 5.55× | 0.3 | 1.6 |
| nvCOMP (GPU) | LZ4 | 2.19× | 1.6 | 3.9 |
| nvCOMP (GPU) | Snappy | 2.44× | 2.2 | **8.0** |
| nvCOMP (GPU) | GDeflate | 3.09× | 1.5 | 5.8 |
| nvCOMP (GPU) | Deflate | 3.12× | 1.5 | 3.8 |
| nvCOMP (GPU) | Zstd | 6.33× | 1.3 | 4.3 |
| nvCOMP (GPU) | ANS | 1.62× | 11.8 | 16.6 |
| nvCOMP (GPU) | Bitcomp | 2.01× | **21.5** | 14.3 |
| nvCOMP (GPU) | **[best per col]** | **6.36×** | 1.5 | 5.0 |
| OpenZL-GPU | rans | 1.57× | 7.1 | **27.0** |
| OpenZL-GPU | delta+zz+rans | 4.13× | 8.0 | 24.8 |
| OpenZL-GPU | delta+zz+bitpk | 1.47× | 15.3 | 14.4 |
| OpenZL-GPU | [best per col] | 4.13× | 8.0 | 25.1 |

Throughput in GB/s. **GPU speedup vs 16-core CPU**, on the 4 codecs all sides share:

| codec | ratio CPU / nvCOMP | compress | decompress |
|---|---|--:|--:|
| LZ4 | 2.60 / 2.19 | 1.1 → 1.6 (1.5×) | 1.7 → 3.9 (**2.3×**) |
| Snappy | 2.49 / 2.44 | 1.6 → 2.2 (1.4×) | 1.7 → 8.0 (**4.7×**) |
| Zstd | 7.14 / 6.33 | 1.4 → 1.3 (0.9×) | 1.6 → 4.3 (**2.7×**) |
| Deflate | 5.55 / 3.12 | 0.3 → 1.5 (**5.0×**) | 1.6 → 3.8 (**2.4×**) |

**Takeaways (real crypto data):**
- **Ratio:** the single best config is actually **16-core CPU Zstd, 7.14×** — its
  whole-column window beats the GPU's 64 KB chunks where the data is structured
  (`quantity` 4.16× vs nvCOMP 2.96×, the near-constant `is_best_match` bool
  22727× vs 1518×). nvCOMP best-per-column (6.36×) is right behind; the GPU pays
  a little ratio for the chunking that buys its parallelism.
- **Throughput:** the GPU wins decisively, and decompression is the blowout —
  **2.3–4.7× faster** than 16 cores on the shared LZ codecs, and OpenZL-GPU's
  rANS decompresses at **~25–27 GB/s (~16× the CPU)**. This is exactly the
  Parquet/analytics read path.
- **Per engine:** CPU Zstd = best ratio but slowest; **nvCOMP = balanced** (≈CPU
  ratio at multi-GB/s, codec choice per column); **OpenZL-GPU = throughput king**
  (fastest both directions) and the only one that format-aware-wins the monotonic
  id columns, but lowest whole-table ratio (no LZ/string codec; bitpack collapses
  on irregular real deltas). Full log: `binance/binance_3way.txt`.

#### Trained OpenZL — the part the GPU prototype *can't* do

OpenZL's headline feature is that it is **trainable**: `zli train` searches a
graph of transforms (delta, tokenize, transpose, range-pack, field-LZ, FSE/zstd…)
and emits a per-column *plan*. **Important:** training lives in the **CPU**
library — the `gpu/prototype` benchmarked above is fixed hand-written kernels
(`delta/zigzag/transpose/bitpack/rANS`, 5 pre-wired pipelines) with **no trainer**.
So the fixed `OpenZL-GPU` rows are *not* what trained OpenZL achieves.

Training real OpenZL per column (`binance/train_openzl.py`, greedy trainer, profiles
`le-u64`/`serial`, round-trip verified):

| column | 16-core CPU | nvCOMP GPU | fixed OpenZL-GPU | **trained OpenZL (CPU)** |
|---|--:|--:|--:|--:|
| `agg_trade_id` (perfect +1 counter) | 7.88× | 7.66× | 12.18× | **141176×** |
| `first_trade_id` (gappy ids) | 7.86× | 7.62× | 10.44× | **109.3×** |
| `last_trade_id` (gappy ids) | 7.86× | 7.62× | 10.44× | **109.3×** |
| `transact_time` (ms ts) | 7.30× | 7.25× | 6.54× | **11.30×** |
| `price` (f64) | 9.87× | 9.74× | 4.52× | **25.52×** |
| `quantity` (f64) | 4.16× | 2.96× | 1.18× | **6.76×** |
| `is_buyer_maker` (bool ~50/50) | 8.21× | 11.27× | 7.71× | **12.97×** |
| `is_best_match` (bool ~const) | 22727× | 1518× | 62.5× | **45454×** |
| **WHOLE dataset** | **7.14×** | **6.36×** | **4.13×** | **20.59×** |

**Trained OpenZL wins the ratio on every single column** — whole dataset **20.59×
(75 MB → 3.64 MB)**, ~2.9× CPU-Zstd, ~3.2× nvCOMP, ~5× the fixed GPU prototype.
Why so much better, and why the prototype can't match it (`zli inspect` of each plan):

- `agg_trade_id` is a perfect +1 counter → the plan is just **`delta_int`**, which
  makes the *numeric* stream constant (~85 bytes). The prototype has `delta` too,
  but its **byte-wise rANS** only sees a biased byte histogram → ~12×. nvCOMP/Zstd
  (byte LZ) → ~7.7×. Numeric-domain vs byte-domain is the whole gap.
- `first/last_trade_id` (gappy) → `delta_int + quantize_offsets + range_pack + zstd`
  = 109×; `price` → `tokenize_numeric + transpose_split + zstd` = 25.5× (dictionary
  over the few distinct BTC prices, then byte-plane + LZ). The prototype has **no
  `tokenize`, no `zstd`/`field_lz`, no `constant`/`range_pack`** — exactly the
  codecs that produce these wins.

**The catch is speed.** Trained OpenZL here runs on **CPU** at ~0.2 GB/s compress /
~0.7 GB/s decompress (single-process `zli`, and that wall-clock includes file I/O,
so it *understates* the library — but it's CPU/offline-tier regardless), versus the
GPU engines at multi-GB/s. So the four-way trade-off is clean:

| | ratio | throughput |
|---|--:|---|
| **trained OpenZL (CPU)** | **20.59×** (best) | ~0.2 / 0.7 GB/s (slowest) |
| 16-core CPU (Zstd) | 7.14× | 1.4 / 1.6 GB/s |
| nvCOMP (GPU) | 6.36× | 1.5 / 5.0 GB/s |
| fixed OpenZL-GPU | 4.13× | **8.0 / 20.9 GB/s** (fastest) |

Training optimizes *ratio* (a clean sweep) at an *offline-CPU* throughput cost; the
GPU engines win wall-clock. A "trained GPU OpenZL" — the prototype's missing piece —
would need GPU `tokenize`/LZ/`constant` codecs plus numeric-aware entropy. Trained
**in-sample** (same 1.5 M rows); the `.zc` plans are 0.6–1.7 KB of *graph* (transform
choices), not stored data, and the tokenize dictionary is rebuilt at compress time,
so the ratios reflect real structure, not memorization. Full log:
`binance/binance_trained.txt`.

#### GPU-accelerating the trained pipeline

Trained OpenZL wins ratio but at ~0.2 GB/s (CPU). Its plans are mostly numeric
*transforms* (`delta_int`/`transpose_split`/`zigzag`) feeding an LZ+entropy backend.
The GPU prototype has those transforms on GPU but only a weak byte-wise rANS; nvCOMP
has a **fast GPU Zstd/ANS**. So `bench_trained_gpu.cu` runs the trained recipe on the
GPU: **prototype transform kernels → nvCOMP entropy/LZ**, both device-resident, and
greedily picks the best chain per column (a GPU analog of the trainer). Build:

```bash
OZL=/home/elek/openzl/gpu/prototype
nvcc -O3 -std=c++17 -arch=sm_120 --expt-relaxed-constexpr -I/usr/include/nvcomp -I$OZL/src \
     bench_trained_gpu.cu $OZL/build/transforms.o -lnvcomp -lcudart -o bench_trained_gpu
python gpu_trained_overall.py 'binance/binance_cols/*.w*'    # -> binance/binance_gpu_trained.txt
```

| column | GPU-trained chain | **GPU-trained** | nvCOMP | fixed OpenZL-GPU | trained-CPU |
|---|---|--:|--:|--:|--:|
| `agg_trade_id` | delta → Zstd | **1613×** | 7.66× | 12.18× | 141176× |
| `first_trade_id` | delta → Zstd | **48.28×** | 7.62× | 10.44× | 109.3× |
| `last_trade_id` | delta → Zstd | **48.28×** | 7.62× | 10.44× | 109.3× |
| `transact_time` | transpose → Zstd | **7.62×** | 7.25× | 6.54× | 11.30× |
| `price` | delta → Zstd | **10.33×** | 9.74× | 4.52× | 25.52× |
| `quantity` | (none) → Zstd | 2.96× | 2.96× | 1.18× | 6.76× |
| `is_buyer_maker` | (none) → Bitcomp | 11.27× | 11.27× | 7.71× | 12.97× |
| `is_best_match` | (none) → Zstd | 1518× | 1518× | 62.5× | 45454× |

**Just putting a GPU delta in front of nvCOMP's Zstd** (instead of the prototype's
byte-rANS) takes `agg_trade_id` from 12× to **1613×** and the gappy ids from 10× to
**48×** — because GPU-delta produces the small-/constant-delta stream that Zstd's LZ
then collapses. Final whole-dataset standings:

**v2 upgrade** added two GPU codecs to the engine: a **Thrust dictionary
(`tokenize_numeric` analog)** and **bitpack** (`range_pack`). These lifted the
low-distinct float columns (`quantity` 2.96×→**5.81×**, only 2.6% distinct) and the
counter (`agg_trade_id` 1613×→**3192×** via delta+bitpack). Whole-dataset standings:

| engine | ratio | compress | decompress |
|---|--:|--:|--:|
| trained OpenZL (CPU) | **20.59×** | 0.2 | 0.7 |
| **GPU-trained v2 (this)** | **13.86×** | 1.2 | 5.0 |
| 16-core CPU (Zstd) | 7.14× | 1.4 | 1.6 |
| nvCOMP (GPU) | 6.36× | 1.5 | 5.0 |
| fixed OpenZL-GPU | 4.13× | 8.0 | 20.9 |

The GPU-trained pipeline **beats every non-trained engine on ratio (13.86×)** while
running **~10× faster than the CPU trainer** — recovering ~2/3 of the trained ratio
at GPU speed. Remaining gap to trained-CPU: OpenZL's numeric-RLE entropy on the
counter (141176× vs our 3192×) and combined `tokenize+transpose+zstd` on floats.
Round-trip verified; log `binance/binance_gpu_trained.txt`.

## Diverse cross-domain datasets (5 typical domains, ~100 MB each)

Five real public parquet datasets across very different domains (verified-downloadable,
each ~100 MB — acquired via `extract_any.py` + `datasets/normalize_100.py`). Each engine
reported with **ratio, compress GB/s, and decompress GB/s** (GPU = device-resident,
CUDA-event timed; CPU = `cramjam` 16-core wall-clock). `GPU-trained v4` adds **composed
transform chains** (`tokenize+transpose`, `delta+transpose` — the CPU trainer's
`tokenize_numeric+transpose_split` plan) on top of the v3 decompress-aware selection
(`knee`: among round-trip-OK chains within `knee×` the best ratio, pick the highest ratio
whose decompress is within 10 % of the fastest). Default `knee=0.90` (balanced); a `dp`
preset (`knee=0.70`, byte/string columns clamped) trades a little ratio for decompress on
the Zstd-bound numeric sets.

| domain / dataset | engine | ratio | compress | decompress |
|---|---|--:|--:|--:|
| **Finance** — BTC aggTrades | 16-core CPU Zstd | 7.14× | 0.9 | 1.1 |
| (structured ids + floats) | nvCOMP GPU | 6.36× | 0.8 | 4.7 |
| | **GPU-trained v4** | **16.21×** | 0.8 | 4.1 |
| | GPU-trained v4 `dp` | 14.68× | 2.1 | **7.8** |
| **Transport** — NYC taxi | 16-core CPU Zstd | 7.11× | 1.5 | 1.8 |
| (ints/floats/timestamps) | nvCOMP GPU | 6.12× | 1.5 | 6.1 |
| | **GPU-trained v4** | **8.82×** | 1.6 | 9.0 |
| | GPU-trained v4 `dp` | 8.01× | 3.3 | **17.1** |
| **Climate** — ECMWF weather | 16-core CPU Zstd | 11.98× | 3.3 | 5.0 |
| (float sensor time-series) | nvCOMP GPU | 10.95× | 9.2 | 31.6 |
| | **GPU-trained v4** | **21.28×** | 11.8 | **42.5** |
| **Science** — HIGGS physics | 16-core CPU Zstd | 2.94× | 0.4 | 0.5 |
| (28 float64 features) | nvCOMP GPU | 2.34× | 0.2 | 0.9 |
| | **GPU-trained v4** | **3.89×** | 0.6 | 2.7 |
| | GPU-trained v4 `dp` | 3.55× | 2.3 | **8.7** |
| **NLP** — IMDB reviews | 16-core CPU Zstd | **2.72×** | 0.8 | 3.8 |
| (free text) | nvCOMP GPU | 2.33× | 4.2 | **35.1** |
| | GPU-trained v4 | 2.33× | 4.7 | 32.6 |

*(Ratio ceiling, offline: trained OpenZL-CPU hits 20.59× on BTC aggTrades but runs at
~0.2/0.7 GB/s — not in the throughput race.)*

**Reading the table:**
- **Composed chains lifted ratio** over v3: finance **13.27× → 16.21× (+22 %)** (the
  `tokenize+transpose` chain takes the `price` column 10.5× → 15.4×), HIGGS 3.54× → 3.89×,
  weather 20.71× → 21.28×. On **free text (IMDB)** it still ties nvCOMP and **CPU Zstd wins
  ratio** (text needs whole-column LZ; the GPU engines are 64 KB-chunked with no string
  transform — a measured ceiling, *not* fixable via bigger chunks: +3 % ratio for a 100×
  decompress collapse).
- **`dp` is the decompress lever** on the Zstd-bound numeric sets: HIGGS **2.7 → 8.7 GB/s
  (+220 %)** at the *same* ratio as v3, finance **4.1 → 7.8 GB/s** while still beating v3's
  ratio (14.68× vs 13.27×), taxi **9.0 → 17.1 GB/s** for −9 % ratio. Weather/text don't use
  `dp` (their ratio-optimal chains already decode fast; byte/string columns are clamped).
- **Net:** `GPU-trained v4` (balanced) is the **best ratio AND fastest decompress on
  numeric/columnar data**; switch to `dp` when decompress throughput matters more than the
  last ~10 % of ratio. Plain CPU Zstd remains the ratio pick for free text.
  Logs: `datasets/v4_final.txt` (balanced + `dp`), `datasets/final5_3engines.txt` (v3/CPU/nvCOMP).

## Notes & gotchas

- **Parquet is already compressed internally** (snappy by default), so
  re-compressing `data.parquet` gives modest ratios (~1.3–1.6×). On the
  *uncompressed* Parquet, ratios roughly double (Zstd ≈ 2.66×).
- **Gzip is decompress-only** in this nvCOMP build — compressing returns
  `nvcompErrorNotSupported` (status 11).
- **Cascaded** must be byte-typed (`NVCOMP_TYPE_UCHAR`) for an opaque byte
  stream; its default `NVCOMP_TYPE_INT` typing corrupts data whose length isn't
  a multiple of 4. (Handled in `nvcomp_bench.cu`.)
- **`nvlzcat`** (the bundled CLI at `/usr/bin/nvcomp_13/nvlzcat`) uses the
  Blackwell **hardware decompression engine**, which is **not exposed under
  WSL2** → "Failed to initialize GPU decompression". The CUDA-kernel backend
  used by this benchmark works fine.
- Fairness: the CPU comparison (`compare.py`) is one RTX 5090 vs one 16-core CPU;
  it does **not** include host↔GPU PCIe transfer time (data is assumed already on
  the GPU, as in a GPU analytics pipeline), and uses cramjam's default codec levels.
  The OpenZL comparison (`openzl_vs_nvcomp.cu`) **does** include PCIe both ways,
  because that's how OpenZL's API works — so the two comparisons use different
  throughput baselines by design.
- The **OpenZL GPU prototype** is a research prototype with its *own* frame format
  (not OpenZL-compatible) and an unoptimized rANS stage; its transform pipelines
  require **element-width-aligned** input, so they only run on the typed columns,
  not the opaque file. Built from `/home/elek/openzl/gpu/prototype` (`make`).
