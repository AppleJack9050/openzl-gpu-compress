#!/usr/bin/env python3
"""Build a ~target-size parquet from Binance daily zips and extract typed columns
to raw little-endian bytes (one dir of <col>.w<W>), for the GPU/CPU benchmarks.

Usage: build_generic.py <zip_glob> <aggTrades|trades> <target_rows> <out.parquet> <cols_dir>
"""
import sys, glob, os, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, numpy as np

zip_glob, schema, target_rows, out_pq, cols_dir = sys.argv[1:6]
target_rows = int(target_rows)

SCHEMAS = {
  'aggTrades': (['agg_trade_id','price','quantity','first_trade_id','last_trade_id',
                 'transact_time','is_buyer_maker','is_best_match'],
               {'agg_trade_id':'int64','price':'float64','quantity':'float64',
                'first_trade_id':'int64','last_trade_id':'int64','transact_time':'int64',
                'is_buyer_maker':'bool','is_best_match':'bool'}),
  'trades':   (['trade_id','price','quantity','quote_quantity','transact_time',
                'is_buyer_maker','is_best_match'],
               {'trade_id':'int64','price':'float64','quantity':'float64',
                'quote_quantity':'float64','transact_time':'int64',
                'is_buyer_maker':'bool','is_best_match':'bool'}),
}
cols, dt = SCHEMAS[schema]
zips = sorted(glob.glob(zip_glob))
print(f"{schema}: {len(zips)} daily zips")
frames, total = [], 0
for z in zips:
    df = pd.read_csv(z, names=cols, dtype=dt)
    frames.append(df); total += len(df)
    if total >= target_rows: break
df = pd.concat(frames, ignore_index=True).iloc[:target_rows].reset_index(drop=True)
df.to_parquet(out_pq, engine='pyarrow', compression='snappy')
print(f"rows: {len(df):,}  ->  {out_pq} = {os.path.getsize(out_pq)/1e6:.1f} MB (snappy)")

# extract typed columns to raw bytes
os.makedirs(cols_dir, exist_ok=True)
NUM = {pa.int64():('<i8',8), pa.int32():('<i4',4), pa.float64():('<f8',8), pa.float32():('<f4',4)}
tbl = pq.read_table(out_pq); extracted = 0
for field in tbl.schema:
    name, t = field.name, field.type
    col = tbl.column(name).combine_chunks()
    if pa.types.is_boolean(t):
        raw = col.to_numpy(zero_copy_only=False).astype(np.uint8).tobytes(); W = 1
    else:
        d, W = NUM[t]; raw = col.to_numpy(zero_copy_only=False).astype(d).tobytes()
    open(f'{cols_dir}/{name}.w{W}','wb').write(raw); extracted += len(raw)
print(f"extracted {extracted/1e6:.0f} MB across {len(tbl.schema)} cols -> {cols_dir}/")
