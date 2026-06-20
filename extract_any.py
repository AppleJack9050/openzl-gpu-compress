#!/usr/bin/env python3
"""Generic parquet -> raw typed-column bytes extractor for ANY parquet dataset.

Each column becomes <cols_dir>/<name>.w<W> (little-endian, nulls filled):
  bool -> u8 (W=1); int/float -> native width; timestamp/date/time -> i64 (W=8);
  string/binary -> concatenated value bytes (W=1). Nested/decimal columns skipped.
Streams row-groups and stops once the raw extract hits <budget_mb> so wildly
different datasets stay comparable and the benchmarks stay fast.

Usage: extract_any.py <parquet> <cols_dir> [raw_budget_mb=300]
"""
import sys, os, re, numpy as np, pyarrow as pa, pyarrow.parquet as pq
import pyarrow.compute as pc

pqpath, cols_dir = sys.argv[1], sys.argv[2]
budget = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
os.makedirs(cols_dir, exist_ok=True)
safe = lambda s: re.sub(r'[^A-Za-z0-9_.-]', '_', s)

def width_of(t):
    if pa.types.is_boolean(t): return 1
    if pa.types.is_integer(t): return t.bit_width // 8
    if pa.types.is_floating(t): return max(t.bit_width // 8, 2)
    if pa.types.is_timestamp(t) or pa.types.is_date(t) or pa.types.is_time(t): return 8
    if (pa.types.is_string(t) or pa.types.is_large_string(t)
        or pa.types.is_binary(t) or pa.types.is_large_binary(t)): return 1
    return None  # nested/decimal/null -> skip

def to_raw(col, t, W):
    col = col.combine_chunks()
    if pa.types.is_boolean(t):
        return col.fill_null(False).to_numpy(zero_copy_only=False).astype(np.uint8).tobytes()
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        col = col.fill_null('');  b = col.buffers()[2]
        return b.to_pybytes() if b is not None else b''
    if pa.types.is_binary(t) or pa.types.is_large_binary(t):
        col = col.fill_null(b'');  b = col.buffers()[2]
        return b.to_pybytes() if b is not None else b''
    if pa.types.is_timestamp(t) or pa.types.is_date(t) or pa.types.is_time(t):
        return pc.cast(col, pa.int64(), safe=False).fill_null(0).to_numpy(zero_copy_only=False).astype('<i8').tobytes()
    # int / float
    arr = col.fill_null(0).to_numpy(zero_copy_only=False)
    return arr.astype(arr.dtype.newbyteorder('<')).tobytes()

pf = pq.ParquetFile(pqpath)
schema = pf.schema_arrow
keep = [(f.name, f.type, width_of(f.type)) for f in schema if width_of(f.type) is not None]
skip = [f"{f.name}:{f.type}" for f in schema if width_of(f.type) is None]
names = [n for n, _, _ in keep]

bufs = {n: [] for n in names}
rows = 0; raw_total = 0
for batch in pf.iter_batches(batch_size=200_000, columns=names):
    t = pa.Table.from_batches([batch])
    for n, typ, W in keep:
        try:
            r = to_raw(t.column(n), typ, W); bufs[n].append(r); raw_total += len(r)
        except Exception as e:
            bufs[n] = None  # mark unextractable
    rows += batch.num_rows
    if raw_total / 1e6 >= budget: break

print(f"{os.path.basename(pqpath)}: rows used={rows:,} of {pf.metadata.num_rows:,}")
total = 0
for n, typ, W in keep:
    if bufs[n] is None:
        print(f"  SKIP(err) {n}:{typ}"); continue
    data = b''.join(bufs[n]);
    if len(data) == 0: print(f"  SKIP(empty) {n}"); continue
    open(f'{cols_dir}/{safe(n)}.w{W}', 'wb').write(data); total += len(data)
    print(f"  {safe(n):28s} {str(typ):20s} {len(data)/1e6:7.1f} MB  W={W}")
if skip: print(f"  (skipped nested/other: {', '.join(skip)})")
print(f"total extracted: {total/1e6:.0f} MB -> {cols_dir}/")
