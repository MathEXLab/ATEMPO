#!/bin/bash
# T2 baselines on the real lag-selection tasks (all methods but TENDE), Table 2 itself is built by notebooks/paper_results.ipynb.
cd /root/emma-code/ATEMPO || exit 1
LOG=results/t2_real
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -u experiments/nlb/t2_real_baselines.py >> "$LOG/run.log" 2>&1
echo "t2_real finished $(date)" >> "$LOG/run.log"
