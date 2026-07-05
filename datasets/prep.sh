#!/bin/bash
# Normalize the 5 downloaded REAL parquet datasets to ~TARGET MB (slice rows) and extract
# their typed columns to raw bytes for the benchmark. Re-uses the parquet files fetched by
# get_more5.sh (more_<k>.parquet). Columns go to datasets/<k>_cols<SUF>/.
# Usage: prep.sh [target_mb=10] [cols_suffix='']
set -e
cd "$(dirname "$0")/.."          # repo root
T="${1:-10}"
SUF="${2:-}"
echo "### normalizing 5 real parquet datasets to ~${T} MB (cols suffix='${SUF}') ###"
for k in astro adtech cyber equity retail; do
  python3 datasets/normalize_100.py "datasets/norm_$k.parquet" "$T" "datasets/more_$k.parquet"
done
echo "### extracting typed columns ###"
for k in adtech cyber equity retail; do
  rm -rf "datasets/${k}_cols${SUF}"
  python3 extract_any.py "datasets/norm_$k.parquet" "datasets/${k}_cols${SUF}" 2000 | tail -1
done
# Gaia nests its scalars in structs and its bulk in list<float> arrays -> special-case it
rm -rf "datasets/astro_cols${SUF}"
python3 extract_flat.py datasets/norm_astro.parquet "datasets/astro_cols${SUF}" 2000 | tail -1
python3 datasets/extract_gaia_spectral.py datasets/norm_astro.parquet "datasets/astro_cols${SUF}"
echo "### raw column sizes per dataset ###"
for k in astro adtech cyber equity retail; do
  printf "%-8s %6s raw  in %s cols\n" "$k" "$(du -sh datasets/${k}_cols${SUF}|cut -f1)" "$(ls datasets/${k}_cols${SUF}|wc -l)"
done
echo PREPDONE
