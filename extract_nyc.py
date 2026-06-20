#!/usr/bin/env python3
"""Extract every column of the NYC fhvhv parquet dataset to raw little-endian
bytes (nyc_cols/<col>.w<W>), so the GPU compressors can be compared per column
and aggregated into an overall dataset result.
"""
import pyarrow as pa, pyarrow.dataset as ds, numpy as np, glob, os

os.makedirs('nyc_cols', exist_ok=True)
dset = ds.dataset(sorted(glob.glob('nyc/fhvhv_*.parquet')))
schema = dset.schema

# arrow type -> (numpy little-endian dtype, element width) ; strings handled separately
NUM = {
    pa.int32():  ('<i4', 4), pa.int64(): ('<i8', 8),
    pa.float64():('<f8', 8), pa.float32():('<f4', 4),
}
total = 0
for field in schema:
    name, t = field.name, field.type
    col = dset.to_table(columns=[name]).column(0).combine_chunks()
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        col = col.fill_null('')
        raw = col.buffers()[2].to_pybytes() if col.buffers()[2] is not None else b''
        W = 1
    elif pa.types.is_timestamp(t):
        raw = col.fill_null(0).to_numpy(zero_copy_only=False).astype('datetime64[us]').astype('<i8').tobytes()
        W = 8
    else:
        dt, W = NUM[t]
        raw = col.fill_null(0).to_numpy(zero_copy_only=False).astype(dt).tobytes()
    path = f'nyc_cols/{name}.w{W}'
    open(path, 'wb').write(raw)
    total += len(raw)
    print(f"{name:24s} {str(t):16s} {len(raw)/1e6:8.1f} MB  W={W}")

print(f"\ntotal extracted: {total/1e9:.2f} GB across {len(schema)} columns")
