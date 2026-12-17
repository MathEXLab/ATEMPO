#!/bin/bash
# One iTransformer arm on the 300-station subset, same recipe as run_w5k_itrans_grid.sh
# (200k-step ceiling, patience 3, batch 1024). Lag sets are the raw top-n of each
# estimator's full-grid profile (w5k_core.pick), the same rule as the ATEMPO arms.
#   ARM=<name> SEED=<int> GPU=<n> [STATIONS=300|all] [MODEL=iTransformer|DLinear|...] [MODE=gather|mask] bash experiments/w5k_itrans_arm.sh
# model_id is w5kgrid_<arm> for the original seed 2021 and w5kgrid_<arm>_s<seed> otherwise,
# which is what notebooks/paper_results.ipynb (collect_runs) parses. MODEL picks the benchmark
# architecture (default iTransformer); the checkpoint folder carries the model name, so DLinear
# runs sit next to the iTransformer runs under the same model_id. recent336 is the full contiguous
# 336 h window (1,680 features), the "let the model find the lags" upper bound.
# MODE=mask presents the arm's lag set as a contiguous 336 h window with the unselected hours
# zeroed (W5K_LAG_MODE=mask in the patched dataset); model_id gets the prefix w5kmask_ instead of
# w5kgrid_ so the notebook can tell the two presentations apart.
set -u
cd "$(dirname "$0")/../WEATHER-5K" || exit 1
GPU=${GPU:-0}; STEPS=${STEPS:-200000}; ARM=${ARM:?}; SEED=${SEED:-2021}; STATIONS=${STATIONS:-300}; MODEL=${MODEL:-iTransformer}; MODE=${MODE:-gather}
if [ "$STATIONS" = "all" ]; then unset W5K_STATION_LIST; STEPS=${STEPS_ALL:-300000}; else export W5K_STATION_LIST=stations_300.txt; fi
ATEMPO24="1 2 4 6 7 11 14 15 18 24 29 48 60 67 71 175 306 329 330 332 333 334 335 336"
# ATEMPO24 with its boundary band (329-336 h, the amortisation ramp) replaced by the next-ranked lags outside it:
# the "refill" row of the band ablation (w5k_band_ablation.py), so Table 1 has an arm free of the artefact
ATEMPO24NB="1 2 4 6 7 11 14 15 18 23 24 27 29 48 60 67 71 72 96 136 144 153 175 306"
ATEMPO48="1 2 3 4 6 7 11 14 15 18 23 24 27 29 34 35 46 48 60 67 71 72 96 116 120 136 141 144 153 167 175 192 207 208 216 254 258 306 327 328 329 330 331 332 333 334 335 336"
RANDOM24="10 11 32 41 65 68 123 127 131 149 152 159 165 202 207 221 258 261 275 292 296 301 320 328"
RANDOM48="7 9 11 21 27 40 43 44 67 75 78 83 87 93 94 97 104 124 125 127 131 137 143 146 149 163 165 166 168 169 197 220 234 243 248 250 256 260 261 268 278 281 294 314 316 319 330 335"
CCMI24="1 2 4 5 6 10 15 16 19 21 22 30 50 52 65 117 121 145 262 273 276 294 299 302"
CCMI48="1 2 4 5 6 10 15 16 17 19 20 21 22 23 27 30 37 43 50 52 65 73 86 105 117 121 145 149 194 233 244 251 262 273 276 281 284 287 289 294 295 298 299 302 313 319 321 328"
NJEE24="2 23 48 101 111 169 194 219 222 228 246 253 256 259 268 275 279 285 296 300 315 324 332 334"
NJEE48="1 2 23 48 61 64 99 101 111 122 162 169 186 191 194 201 210 214 219 222 224 228 231 236 246 253 256 259 268 271 275 279 281 283 285 293 296 300 310 315 319 321 324 330 332 334 335 336"
NPEET24="1 2 4 6 8 9 10 11 12 14 15 17 18 21 22 25 26 27 29 33 35 42 43 59"
NPEET48="1 2 3 4 6 7 8 9 10 11 12 13 14 15 17 18 20 21 22 23 25 26 27 28 29 30 31 32 33 35 36 38 39 40 41 42 43 45 47 49 54 59 62 72 76 77 92 127"
PCMI24="3 6 12 21 24 36 48 60 72 84 96 108 120 132 144 168 180 192 216 240 264 288 312 336"
PCMI48="3 6 9 12 18 21 24 30 36 42 45 48 54 60 66 69 72 84 93 96 108 117 120 132 141 144 156 165 168 180 189 192 204 213 216 228 237 240 252 261 264 276 285 288 300 312 324 336"
LIANG48="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 44 45 46 47 48 69 70 71 72 94 95 96 119 120 143"
DTW48="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 30 33 36 39 42 45 48 51 54 57 60 63 66 69 72 75 78 84 96 120"
MINE24="25 44 50 52 57 70 81 94 117 127 140 143 166 174 178 214 220 234 251 258 300 302 309 316"
MINE48="17 25 33 36 38 44 50 52 57 59 70 75 79 81 93 94 96 103 112 117 127 140 143 166 174 178 198 214 220 228 231 234 238 241 246 251 258 277 279 282 285 300 302 309 312 314 316 327"
case $ARM in
  recent24) SEQ=24; LAGS="" ;;          recent48) SEQ=48; LAGS="" ;;   recent336) SEQ=336; LAGS="" ;;
  atempo24) SEQ=24; LAGS="$ATEMPO24" ;; atempo48) SEQ=48; LAGS="$ATEMPO48" ;;
  atempo24nb) SEQ=24; LAGS="$ATEMPO24NB" ;;
  random24) SEQ=24; LAGS="$RANDOM24" ;; random48) SEQ=48; LAGS="$RANDOM48" ;;
  ccmi24)   SEQ=24; LAGS="$CCMI24" ;;   ccmi48)   SEQ=48; LAGS="$CCMI48" ;;
  njee24)   SEQ=24; LAGS="$NJEE24" ;;   njee48)   SEQ=48; LAGS="$NJEE48" ;;
  npeet24)  SEQ=24; LAGS="$NPEET24" ;;  npeet48)  SEQ=48; LAGS="$NPEET48" ;;
  pcmi24)   SEQ=24; LAGS="$PCMI24" ;;   pcmi48)   SEQ=48; LAGS="$PCMI48" ;;
  mine24)   SEQ=24; LAGS="$MINE24" ;;   mine48)   SEQ=48; LAGS="$MINE48" ;;
  liang48)  SEQ=48; LAGS="$LIANG48" ;;  dtw48)    SEQ=48; LAGS="$DTW48" ;;
  # reviewer response, comment 2: season-specific ATEMPO sets (one per calendar quarter of the forecast
  # origin) and the pooled set from the same te_h256 fits, both from new_experiments/w5k_seasonal_sets.py
  atempo48seas) SEQ=48; LAGS=""; SEASONAL=../new_experiments/results/w5k_seasonal/sets.json ;;
  atempo48p256) SEQ=48; LAGS=$(../.venv/bin/python -c "import json;print(' '.join(map(str,json.load(open('../new_experiments/results/w5k_seasonal/sets.json'))['pooled'])))") ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
PFX=w5kgrid
if [ "$MODE" = "mask" ]; then
  if [ -z "$LAGS" ]; then
    # the benchmark window as a lag set: recentN masked = 336 h window with only the last N hours kept
    case $ARM in recent24|recent48) LAGS=$(seq -s' ' 1 "$SEQ");; *) echo "MODE=mask needs a lag-set arm, not $ARM"; exit 1;; esac
  fi
  export W5K_LAG_MODE=mask; SEQ=336; PFX=w5kmask
else
  unset W5K_LAG_MODE
fi
# VARIANT=noinstnorm: iTransformer without its per-window instance normalisation (control for the masked-window confound).
# VARIANT=nomarks:    masked mode with the calendar marks of the blanked hours zeroed as well (W5K_MASK_MARKS=1).
# Either appends _<VARIANT> to the model id, so the run sits beside the others as its own arm.
VARIANT=${VARIANT:-}
unset W5K_NO_INSTNORM W5K_MASK_MARKS
case $VARIANT in
  "") ;;
  noinstnorm) export W5K_NO_INSTNORM=1 ;;
  nomarks) [ "$MODE" = "mask" ] || { echo "VARIANT=nomarks needs MODE=mask"; exit 1; }; export W5K_MASK_MARKS=1 ;;
  *) echo "unknown VARIANT $VARIANT"; exit 1 ;;
esac
# exported only after the mask block, which builds the lag list for a masked recentN arm
if [ -n "$LAGS" ]; then export W5K_LAG_SET="$LAGS"; else unset W5K_LAG_SET; fi
if [ -n "${SEASONAL:-}" ]; then export W5K_LAG_SET_SEASONAL="$SEASONAL"; else unset W5K_LAG_SET_SEASONAL; fi
if [ "$SEQ" = "336" ]; then export W5K_TEST_BATCH_MULT=1; else unset W5K_TEST_BATCH_MULT; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BS=1024; VAL=20000; AMP=""
if [ "$MODEL" = "Pyraformer" ] && [ "$SEQ" = "336" ]; then
  # Pyraformer keeps (batch, heads, 441, 441) attention tensors over the 336+84+21-token pyramid for
  # backward. Measured peak per train step (scratch probe, RTX 4090): fp32 74 MB/sample, autocast
  # 58 MB/sample, so batch 1024 needs ~75 GB and batch 512 ~30 GB even in mixed precision: neither
  # ever fits a 24 GB card. This cell therefore runs batch 256 under the benchmark's mixed-precision
  # flag (14.8 GB peak) with a 4x step ceiling and 4x validation interval, so every run still sees
  # the same number of samples, validates at the same points in sample space and keeps the same
  # cosine schedule over its budget. The one recipe deviation in the model table; footnote it.
  BS=256; STEPS=$((STEPS * 4)); VAL=80000; AMP="--use_amp"
fi   # a 336 h Pyraformer run sits at ~22 GB with several GB fragmented; this keeps it inside a shared 24 GB card   # eval batch 1024 on the long window (attention over 336+ tokens at 10240 x 8 heads does not fit)
if [ "$STATIONS" = "all" ]; then
  # model ids of the existing all-station runs (parsed by notebooks/paper_results.ipynb)
  case $ARM in recent48) MID="w5k_contig48_pl168" ;; atempo48) MID="w5kall_atempo48" ;; *) MID="w5kall_${ARM}" ;; esac
  [ "$SEED" != "2021" ] && MID="${MID}_s${SEED}"
elif [ "$SEED" = "2021" ]; then MID="${PFX}_${ARM}${VARIANT:+_$VARIANT}"; else MID="${PFX}_${ARM}${VARIANT:+_$VARIANT}_s${SEED}"; fi
if ls "checkpoints/global_forecast_${MODEL}_${MID}_Global_"*/metric.csv >/dev/null 2>&1; then echo "=== $MODEL ARM $ARM seed=$SEED stations=$STATIONS already done, skipping ==="; exit 0; fi
echo "=== $MODEL ARM $ARM mode=$MODE${VARIANT:+ variant=$VARIANT} seed=$SEED stations=$STATIONS seq_len=$SEQ steps=$STEPS batch=$BS${AMP:+ amp} gpu=$GPU lags=[${LAGS:-contiguous}]  $(date +%F\ %H:%M) ==="
../.venv/bin/python -u run.py \
  --task_name global_forecast --is_training 1 \
  --root_path ./WEATHER-5K --model_id "$MID" \
  --model "$MODEL" --data Global_Weather_Station --features M \
  --seq_len "$SEQ" --label_len 24 --pred_len 168 \
  --e_layers 3 --d_layers 1 --factor 3 \
  --enc_in 5 --dec_in 5 --c_out 5 --des Exp \
  --d_model 512 --d_ff 512 --itr 1 --num_workers 8 --target TMP \
  --train_steps "$STEPS" --val_steps "$VAL" --batch_size "$BS" \
  --patience 3 --gpu "$GPU" --lradj cosine_iter --inverse --seed "$SEED" $AMP
echo "=== $MODEL ARM $ARM seed=$SEED stations=$STATIONS DONE $(date +%F\ %H:%M) ==="
