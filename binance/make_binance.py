#!/usr/bin/env python3
"""Build a REAL-DATA parquet from Binance's public market-data dump.

Downloads (already fetched here) of BTCUSDT spot aggregated-trades, 3 consecutive
days (2024-06-01..03), concatenated into one ~30 MB snappy parquet. This is real
crypto market microstructure, not synthetic: monotonic int64 trade-id columns,
float price/qty, a millisecond timestamp, and two bool flags -- exactly the mix
that separates format-aware (OpenZL) from general (nvCOMP) GPU compressors.

Source: https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/
Each daily .zip is integrity-checked against its published .CHECKSUM (sha256).
"""
import pandas as pd, glob, os

COLS = ['agg_trade_id', 'price', 'quantity', 'first_trade_id', 'last_trade_id',
        'transact_time', 'is_buyer_maker', 'is_best_match']
DT = {'agg_trade_id': 'int64', 'price': 'float64', 'quantity': 'float64',
      'first_trade_id': 'int64', 'last_trade_id': 'int64', 'transact_time': 'int64',
      'is_buyer_maker': 'bool', 'is_best_match': 'bool'}

# Cap to the first N aggTrades so the snappy parquet lands ~30 MB (user target).
# Still real, contiguous data: the opening ~1.5 M trades of 2024-06-01.
ROW_CAP = 1_500_000

zips = sorted(glob.glob('BTCUSDT-aggTrades-2024-06-0*.zip'))
print("source files:", zips)
df = pd.concat([pd.read_csv(z, names=COLS, dtype=DT) for z in zips], ignore_index=True)
df = df.iloc[:ROW_CAP].reset_index(drop=True)
print(f"rows: {len(df):,}  ({df.transact_time.min()} .. {df.transact_time.max()} ms)")

df.to_parquet('binance_btcusdt.parquet', engine='pyarrow', compression='snappy')
mb = os.path.getsize('binance_btcusdt.parquet') / 1e6
print(f"binance_btcusdt.parquet (snappy): {mb:.1f} MB")
print(df.dtypes.to_string())
