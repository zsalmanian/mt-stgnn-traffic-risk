#!/usr/bin/env bash
# Paper 1 pipeline on GPU: PEMS04 / PEMS08 flow forecasting + high-risk-state prediction.
# Data: data/PEMS04/{pems04.npz,distance.csv}, data/PEMS08/{pems08.npz,distance.csv}
#   bash run_all.sh                         # defaults below
#   SEEDS="0" EPOCHS=30 bash run_all.sh     # quick run
# Safe to restart: finished runs (saved model files) are skipped.
set -eo pipefail
cd "$(dirname "$0")"
SEEDS="${SEEDS:-0 1 2}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-15}"
DEVICE="${DEVICE:-auto}"
DATASETS="${DATASETS:-pems04 pems08}"
EXTRA="${EXTRA:-}"          # extra train.py flags, e.g. "--batch 64"

# keep the earlier CPU pilot results apart from the new runs
if [ -f results/results.csv ] && [ ! -f results/.gpu_run ]; then
  mv results results_cpu_pilot; mv models models_cpu_pilot 2>/dev/null || true
fi
mkdir -p results models; touch results/.gpu_run

for d in $DATASETS; do
  grep -q "^$d,ha," results/results.csv 2>/dev/null || python src/train.py --data $d --model ha
  grep -q "^$d,linear," results/results.csv 2>/dev/null || python src/train.py --data $d --model linear
  for s in $SEEDS; do
    for m in mtstgnn single_task no_graph no_adaptive lstm; do
      [ -f models/${d}_${m}_s${s}.pt ] && continue
      python src/train.py --data $d --model $m --seed $s --epochs $EPOCHS \
             --patience $PATIENCE --device $DEVICE $EXTRA 2>&1 | tee -a results/train_log.txt
    done
    for m in mtstgnn no_graph; do
      grep -q "^$d,$m,$s," results/onset.csv 2>/dev/null || python src/onset.py --data $d --model $m --seed $s
    done
  done
done
python src/analyze.py
