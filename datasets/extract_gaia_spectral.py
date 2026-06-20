#!/usr/bin/env python3
"""Pull Gaia's spectral_coefficients list<float> values out as flat float columns.
extract_flat.py flattens structs but leaves list<> columns nested (skipped), yet those
arrays hold the bulk of Gaia's bytes -- so add them as raw little-endian f4 streams.

Usage: extract_gaia_spectral.py <gaia.parquet> <cols_dir>
"""
import sys, numpy as np, pyarrow.parquet as pq

pqpath, cols_dir = sys.argv[1], sys.argv[2]
pf = pq.ParquetFile(pqpath)
if 'spectral_coefficients' not in pf.schema_arrow.names:
    print("  (no spectral_coefficients column; nothing to add)"); sys.exit(0)
chunks = {'coeff': [], 'coeff_error': []}
for batch in pf.iter_batches(batch_size=20000, columns=['spectral_coefficients']):
    sc = batch.column(0)                       # StructArray<coeff:list<float>, coeff_error:list<float>>
    for field in ('coeff', 'coeff_error'):
        chunks[field].append(sc.field(field).flatten().to_numpy(zero_copy_only=False).astype('<f4'))
for field in ('coeff', 'coeff_error'):
    arr = np.concatenate(chunks[field]) if chunks[field] else np.empty(0, '<f4')
    arr.tofile(f'{cols_dir}/spectral_{field}.w4')
    print(f"  spectral_{field}.w4: {arr.nbytes/1e6:.1f} MB  ({arr.size:,} floats)")
