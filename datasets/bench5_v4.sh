#!/bin/bash
# 5-domain benchmark for GPU-trained v4 (composed chains + knee preset).
# Runs each dataset at balanced (0.90) and decompress-priority (dp) knees.
cd "$(dirname "$0")/.."   # repo root
names=(Finance_BTC_aggTrades Transport_NYC_taxi Climate_ECMWF_weather Science_HIGGS NLP_IMDB_reviews)
globs=("binance/binance_cols/*.w*" "datasets/taxi_cols/*.w*" "datasets/weather_cols/*.w*" "datasets/higgs_cols/*.w*" "datasets/imdb_cols/*.w*")
for knee in 0.90 dp; do
  echo "######################## KNEE=$knee ########################"
  for i in "${!names[@]}"; do
    echo "########## ${names[$i]} ##########"
    python gpu_trained_overall.py "${globs[$i]}" "$knee" 2>&1 | grep -E "WHOLE|MB ->"
  done
done
echo ALLDONE
