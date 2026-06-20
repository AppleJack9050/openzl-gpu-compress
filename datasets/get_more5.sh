#!/bin/bash
# Acquire + extract 5 NEW diverse parquet datasets for the GPU-compression benchmark.
cd "$(dirname "$0")"   # repo datasets/ dir
declare -A URL
URL[astro]="https://huggingface.co/datasets/MultimodalUniverse/gaia/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
URL[adtech]="https://huggingface.co/datasets/reczoo/Criteo_x1/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
URL[cyber]="https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
URL[retail]="https://huggingface.co/datasets/hsnalmasri/favorita/resolve/main/train.parquet"
URL[equity]="https://huggingface.co/datasets/paperswithbacktest/Stocks-Daily-Price/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"

for k in astro adtech cyber retail equity; do
  echo "=== download $k ==="
  curl -sL "${URL[$k]}" -o more_$k.parquet
  printf "  magic="; head -c4 more_$k.parquet; printf "  size=%s\n" "$(du -h more_$k.parquet | cut -f1)"
done

for k in astro adtech cyber retail equity; do
  echo "=== extract $k ==="
  python3 ../extract_any.py more_$k.parquet ${k}_cols 150 2>&1 | tail -40
done
echo GETDONE
