#!/usr/bin/env python3
"""Extract typed columns from data.parquet as raw little-endian binary, so the
GPU compressors can be compared on individual columns (where OpenZL's
format-aware transforms apply).  Parquet is columnar, so per-column compression
is the realistic case.
"""
import pyarrow.parquet as pq, numpy as np

t = pq.read_table('data.parquet')
cols = {
    'col_order_id.i64': t['order_id'].to_numpy().astype('<i8'),                       # sequential 1..5M
    'col_user_id.i64' : t['user_id'].to_numpy().astype('<i8'),                        # random 1..200k
    'col_ts.i64'      : t['ts'].to_numpy().astype('datetime64[s]').astype('<i8'),     # monotonic
    'col_price.f64'   : t['price'].to_numpy().astype('<f8'),                          # skewed float
}
for name, a in cols.items():
    np.ascontiguousarray(a).tofile(name)
    print(f"{name:20s} {a.nbytes/1e6:7.2f} MB  ({len(a):,} x {a.dtype.itemsize}B)")
