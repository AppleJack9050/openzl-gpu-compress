#!/usr/bin/env python3
"""Generate a realistic test parquet file for nvCOMP benchmarking.

Produces two files:
  data.parquet              - default (snappy-compressed) - a realistic real-world file
  data_uncompressed.parquet - compression='none'         - exposes raw redundancy to nvCOMP
"""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

rng = np.random.default_rng(42)
N = 5_000_000  # rows

# --- A realistic e-commerce transactions table -----------------------------
order_id   = np.arange(1, N + 1, dtype=np.int64)                      # monotonic
ts         = (1_700_000_000 + np.cumsum(rng.integers(0, 5, N))).astype('datetime64[s]')
user_id    = rng.integers(1, 200_000, N, dtype=np.int64)             # medium cardinality
country    = rng.choice(['US', 'GB', 'DE', 'FR', 'JP', 'IN', 'BR', 'CA', 'AU', 'CN'],
                        N, p=[.30, .12, .10, .08, .08, .10, .06, .06, .05, .05])
category   = rng.choice(['electronics', 'books', 'clothing', 'home', 'toys',
                         'grocery', 'sports', 'beauty'], N)
price      = np.round(rng.gamma(2.0, 25.0, N), 2)                     # skewed float
quantity   = rng.integers(1, 11, N, dtype=np.int32)
discount   = np.round(rng.beta(2, 8, N), 3).astype(np.float32)
is_prime   = rng.random(N) < 0.42                                     # boolean
status     = rng.choice(['completed', 'shipped', 'pending', 'cancelled', 'returned'],
                        N, p=[.55, .20, .12, .08, .05])

table = pa.table({
    'order_id':  order_id,
    'ts':        ts,
    'user_id':   user_id,
    'country':   country,
    'category':  category,
    'price':     price,
    'quantity':  quantity,
    'discount':  discount,
    'is_prime':  is_prime,
    'status':    status,
})

pq.write_table(table, 'data.parquet', compression='snappy')
pq.write_table(table, 'data_uncompressed.parquet', compression='none')

import os
for f in ('data.parquet', 'data_uncompressed.parquet'):
    print(f'{f:28s} {os.path.getsize(f)/1e6:8.2f} MB')
print(f'rows={N:,}  cols={table.num_columns}')
