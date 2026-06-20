#!/usr/bin/env python3
"""A mixed-type parquet dataset + raw per-column extracts for GPU compression tests.

Writes mixed.parquet and one raw little-endian file per column named
`mx_<col>.w<W>` (W = element width in bytes; strings are byte streams, W=1),
so bench_resident.cu can be run per column with the right element width.
"""
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, os, binascii

rng = np.random.default_rng(7)
N = 4_000_000

# ---- numeric / bool columns ------------------------------------------------
seq_id   = np.arange(N, dtype='<i8')                                  # sequential int64
rand_i32 = rng.integers(0, 1_000_000, N, dtype='<i4')                # random int32
temp_i16 = rng.integers(-40, 1000, N).astype('<i2')                  # small-range int16
flag_b   = (rng.random(N) < 0.37)                                    # bool
price_f64= np.round(rng.gamma(2.0, 20.0, N), 2).astype('<f8')        # skewed float64
score_f32= rng.normal(0.5, 0.15, N).astype('<f4')                   # gaussian float32

# ---- string columns --------------------------------------------------------
# low cardinality (a handful of repeated values)
countries = np.array(['US','GB','DE','FR','JP','IN','BR','CA','AU','CN'])
country   = countries[rng.integers(0, len(countries), N)]
# high cardinality, unique-ish: 16 hex chars from 8 random bytes
uuid_bytes = rng.integers(0, 256, N*8, dtype=np.uint8).tobytes()
uuid_hex   = binascii.hexlify(uuid_bytes)                            # 16*N contiguous hex bytes
uuid       = np.frombuffer(uuid_hex, dtype='S16').astype(str)
# free text: short sentences drawn from a small vocabulary (repetition like real logs)
vocab = np.array(('the quick brown fox jumps over lazy dog user login failed retry '
                  'order shipped pending error timeout success connection reset payment '
                  'approved declined cart checkout session expired token invalid').split())
nwords = rng.integers(4, 11, N)
flat   = vocab[rng.integers(0, len(vocab), nwords.sum())]
text   = np.array([' '.join(flat[s-l:s]) for l, s in zip(nwords, np.cumsum(nwords))], dtype=object)

tbl = pa.table({'seq_id':seq_id,'rand_i32':rand_i32,'temp_i16':temp_i16,'flag':flag_b,
                'price_f64':price_f64,'score_f32':score_f32,
                'country':country,'uuid':uuid,'text':text})
pq.write_table(tbl, 'mixed.parquet', compression='zstd')

# ---- raw extracts ----------------------------------------------------------
def dump(name, buf, W):
    open(name, 'wb').write(buf)
    print(f"{name:22s} {len(buf)/1e6:8.2f} MB   W={W}")

dump('mx_seq_id.w8',   seq_id.tobytes(),    8)
dump('mx_rand_i32.w4', rand_i32.tobytes(),  4)
dump('mx_temp_i16.w2', temp_i16.tobytes(),  2)
dump('mx_flag.w1',     flag_b.astype('i1').tobytes(), 1)
dump('mx_price_f64.w8',price_f64.tobytes(), 8)
dump('mx_score_f32.w4',score_f32.tobytes(), 4)
dump('mx_country.w1',  '\n'.join(country).encode(),   1)
dump('mx_uuid.w1',     uuid_hex,                        1)   # the raw hex byte stream
dump('mx_text.w1',     '\n'.join(text).encode(),       1)
print(f"\nmixed.parquet {os.path.getsize('mixed.parquet')/1e6:.2f} MB   rows={N:,} cols={tbl.num_columns}")
