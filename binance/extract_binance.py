#!/usr/bin/env python3
"""Extract every column of binance_btcusdt.parquet to raw little-endian bytes
(binance_cols/<col>.w<W>) so the GPU compressors can be compared per column and
aggregated into one whole-dataset result (same harness as extract_nyc.py)."""
import pyarrow as pa, pyarrow.parquet as pq, numpy as np, os

os.makedirs('binance_cols', exist_ok=True)
tbl = pq.read_table('binance_btcusdt.parquet')

NUM = {pa.int32(): ('<i4', 4), pa.int64(): ('<i8', 8),
       pa.float64(): ('<f8', 8), pa.float32(): ('<f4', 4)}
total = 0
for field in tbl.schema:
    name, t = field.name, field.type
    col = tbl.column(name).combine_chunks()
    if pa.types.is_boolean(t):
        raw = col.to_numpy(zero_copy_only=False).astype(np.uint8).tobytes()
        W = 1
    elif pa.types.is_timestamp(t):
        raw = col.to_numpy(zero_copy_only=False).astype('datetime64[us]').astype('<i8').tobytes()
        W = 8
    else:
        dt, W = NUM[t]
        raw = col.to_numpy(zero_copy_only=False).astype(dt).tobytes()
    open(f'binance_cols/{name}.w{W}', 'wb').write(raw)
    total += len(raw)
    print(f"{name:18s} {str(t):12s} {len(raw)/1e6:8.1f} MB  W={W}")

print(f"\ntotal extracted: {total/1e6:.1f} MB across {len(tbl.schema)} columns")
