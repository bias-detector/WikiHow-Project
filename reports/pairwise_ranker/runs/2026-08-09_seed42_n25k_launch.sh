#!/bin/zsh
set -euo pipefail
cd "/Users/adil.shamim/Desktop/RESEARCH/wikihow-text-analysis"
RUN_ID="2026-08-09_seed42_n25k"
LOG="reports/pairwise_ranker/runs/${RUN_ID}_run.log"
echo "==== relaunch $(date '+%Y-%m-%d %H:%M:%S') ====" >> "$LOG"
# no_context checkpoint already exists from debug epoch-1; retrain fully both modes
exec caffeinate -dims .venv/bin/python -u -m code.analysis.pairwise_ranker.run_all \
  --run-id "$RUN_ID" \
  --seed 42 \
  --max-train-pairs 25000 \
  --context-train-limit 25000 \
  --context-workers 4 \
  --epochs 6 \
  --batch-size 64 \
  --max-len 128 \
  --patience 2 \
  --skip-dataset \
  --modes no_context with_context \
  >> "$LOG" 2>&1
