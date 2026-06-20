#!/usr/bin/env python3
"""Like extract_any.py but FLATTENS struct columns one/two levels first, so datasets
that nest their scalar fields inside structs (e.g. Gaia: astrometry.ra, photometry.*,
gspphot.*) still yield flat typed columns. List/array fields remain nested -> skipped.

Usage: extract_flat.py <parquet> <cols_dir> [raw_budget_mb=300]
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
    return None

def to_raw(col, t, W):
    col = col.combine_chunks()
    if pa.types.is_boolean(t):
        return col.fill_null(False).to_numpy(zero_copy_only=False).astype(np.uint8).tobytes()
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        col = col.fill_null(''); b = col.buffers()[2]
        return b.to_pybytes() if b is not None else b''
    if pa.types.is_binary(t) or pa.types.is_large_binary(t):
        col = col.fill_null(b''); b = col.buffers()[2]
        return b.to_pybytes() if b is not None else b''
    if pa.types.is_timestamp(t) or pa.types.is_date(t) or pa.types.is_time(t):
        return pc.cast(col, pa.int64(), safe=False).fill_null(0).to_numpy(zero_copy_only=False).astype('<i8').tobytes()
    arr = col.fill_null(0).to_numpy(zero_copy_only=False)
    return arr.astype(arr.dtype.newbyteorder('<')).tobytes()

pf = pq.ParquetFile(pqpath)
bufs = {}; order = []; rows = 0; raw_total = 0; skip = set()
for batch in pf.iter_batches(batch_size=50_000):
    t = pa.Table.from_batches([batch])
    for _ in range(2):  # flatten struct columns up to two levels deep
        if any(pa.types.is_struct(f.type) for f in t.schema): t = t.flatten()
        else: break
    for f in t.schema:
        W = width_of(f.type)
        if W is None: skip.add(f"{f.name}:{f.type}"); continue
        key = (f.name, W)
        try:
            r = to_raw(t.column(f.name), f.type, W)
        except Exception:
            continue
        if key not in bufs: bufs[key] = []; order.append((f.name, str(f.type), W))
        bufs[key].append(r); raw_total += len(r)
    rows += batch.num_rows
    if raw_total / 1e6 >= budget: break

print(f"{os.path.basename(pqpath)}: rows used={rows:,} of {pf.metadata.num_rows:,}")
total = 0
for name, typ, W in order:
    data = b''.join(bufs[(name, W)])
    if not data: continue
    open(f'{cols_dir}/{safe(name)}.w{W}', 'wb').write(data); total += len(data)
    print(f"  {safe(name):34s} {typ:18s} {len(data)/1e6:7.1f} MB  W={W}")
if skip: print(f"  (skipped nested/list: {len(skip)} cols)")
print(f"total extracted: {total/1e6:.0f} MB -> {cols_dir}/")
