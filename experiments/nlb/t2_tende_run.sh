#!/bin/bash
# TENDE (the published per-cell estimator) on the four real lag-selection tasks, one worker per task,
# two per GPU; then the full evaluation across all cached methods (Table 2 is built by notebooks/paper_results.ipynb).
cd /root/emma-code/ATEMPO || exit 1
LOG=results/t2_real
pids=()
i=0
for task in rtt nlb_task nlb_neural mcmaze; do
  gpu=$(( (i % 2) == 0 ? 2 : 3 ))
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -u experiments/nlb/t2_real_baselines.py --tasks "$task" --methods tende \
    >> "$LOG/tende_$task.log" 2>&1 &
  pids+=($!); i=$((i+1))
done
wait "${pids[@]}"
.venv/bin/python -u experiments/nlb/t2_real_baselines.py --eval-only \
  --methods pcmi dtw liang mine ccmi njee npeet tende >> "$LOG/tende_run.log" 2>&1
echo "t2_tende finished $(date)" >> "$LOG/tende_run.log"
