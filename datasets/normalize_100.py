#!/usr/bin/env python3
"""Normalize a parquet dataset to ~target MB: concat source shard(s), then slice
rows so the snappy parquet lands near target. Usage:
  normalize_100.py <out.parquet> <target_mb> <src1.parquet> [src2 ...]
"""
import sys, os, pyarrow as pa, pyarrow.parquet as pq

out, target_mb, srcs = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
tabs = [pq.read_table(s) for s in srcs]
t = pa.concat_tables(tabs, promote_options='permissive') if len(tabs) > 1 else tabs[0]

tmp = out + '.tmp'
pq.write_table(t, tmp, compression='snappy')
sz = os.path.getsize(tmp) / 1e6
if sz > target_mb * 1.12:                      # too big -> slice rows to target
    n = int(len(t) * target_mb / sz)
    pq.write_table(t.slice(0, n), out, compression='snappy')
    os.remove(tmp)
else:
    os.replace(tmp, out)
md = pq.read_metadata(out)
print(f"{os.path.basename(out)}: {os.path.getsize(out)/1e6:.1f} MB, {md.num_rows:,} rows, {md.num_columns} cols")
