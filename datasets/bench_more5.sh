#!/bin/bash
cd "$(dirname "$0")/.."   # repo root
names=(Astronomy_Gaia AdTech_Criteo Cyber_CIC-IDS2017 Retail_Favorita Equities_StocksDaily)
dirs=(datasets/astro_cols datasets/adtech_cols datasets/cyber_cols datasets/retail_cols datasets/equity_cols)
for i in "${!names[@]}"; do
  echo "########## ${names[$i]} ##########"
  python3 compare3.py "${dirs[$i]}/*.w*" 2>/dev/null | grep -E "CPU \(16-core\)  Zstd|nvCOMP \(GPU\)   \[best"
  printf "GPU-trained v4 balanced "; python3 gpu_trained_overall.py "${dirs[$i]}/*.w*" 0.90 2>/dev/null | grep WHOLE
  printf "GPU-trained v4 dp       "; python3 gpu_trained_overall.py "${dirs[$i]}/*.w*" dp   2>/dev/null | grep WHOLE
done
echo ALLDONE
