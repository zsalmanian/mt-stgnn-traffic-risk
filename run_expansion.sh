#!/usr/bin/env bash
# Paper 1 — extra experiments for the revised manuscript.
#  0) seed-0 models for the case-study analyses (tag "cs" -> results_cs.csv, main tables untouched)
#  1) sensitivity to the risk-loss weight lambda and the risk threshold rho (PEMS08, 3 seeds)
#  2) case-study analyses (regimes, time of day, detectors, example day, learned graph, latency)
# The model is small, so several runs share the GPU in parallel (GPU_JOBS, default 3).
set -eo pipefail
cd "$(dirname "$0")"
EPOCHS="${EPOCHS:-100}"
EXTRA="${EXTRA:-}"
GPU_JOBS="${GPU_JOBS:-3}"
mkdir -p models results logs_exp

{
  for d in pems04 pems08; do
    for m in mtstgnn single_task no_graph lstm; do
      [ -f models/${d}_${m}_s0_cs.pt ] || echo "$d $m 0 cs --tag cs"
    done
  done
  for s in 0 1 2; do
    for lam in 0.1 1.0; do
      [ -f models/pems08_mtstgnn_s${s}_lam${lam}.pt ] || echo "pems08 mtstgnn $s lam${lam} --lambda_r $lam --tag lam${lam}"
    done
    for rho in 0.5 0.7; do
      [ -f models/pems08_mtstgnn_s${s}_rho${rho}.pt ] || echo "pems08 mtstgnn $s rho${rho} --rho $rho --tag rho${rho}"
    done
  done
} | xargs -P "$GPU_JOBS" -L 1 sh -c \
  'd=$0; m=$1; s=$2; t=$3; shift 3; python src/train.py --data $d --model $m --seed $s --epochs '"$EPOCHS"' --patience 15 --threads 1 '"$EXTRA"' "$@" > logs_exp/${d}_${m}_s${s}_${t}.log 2>&1 && echo "done $d $m s$s $t" || echo "FAILED $d $m s$s $t (see logs_exp)"'

for rho in 0.5 0.7; do
  grep -q "^pems08,ha," results/results_rho${rho}.csv 2>/dev/null || \
    python src/train.py --data pems08 --model ha --rho $rho --tag rho${rho} | tail -n 1
done
python src/sens_summary.py
python src/case_study.py --tag cs --seeds 0
echo "EXPANSION DONE"
