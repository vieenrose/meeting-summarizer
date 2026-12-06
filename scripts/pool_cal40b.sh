#!/usr/bin/env bash
# 2026-11-11 pool calibration, 2nd try: runs/tgtq is an older, shorter q38 recipe (0.31 vs 0.42 on MoneyShow) → the intersection kept only ~6 items/meeting.
# A fresh q38 RD sample A with the SAME recipe as sample B (GPU0, port 8792) replaces it; items both A and B answer are kept; then the 8 Spark seeds are scored.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500; R=reports/pool_cal40.txt; mkdir -p reports/pool_cal40
CUDA_VISIBLE_DEVICES=0 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8792 --max-context 98304 --kv-capacity auto --max-concurrency 8 --max-pending-requests 64 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/q38_gpu0.log 2>&1 & G=$!
until curl -sf localhost:8792/v1/models >/dev/null; do sleep 5; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for s in moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts; do IFS=: read D TR <<< "$s"
  python3 eval/tgt_go.py data/split_rdb_$D.json $TR /nonexistent runs/student/q38rdA-pool-$D --parallel 6 --model q38 --url http://127.0.0.1:8792/v1/chat/completions > logs/rdb/q38rdA-pool-$D.out 2>&1
  echo "gen q38rdA-pool-$D $(ls runs/student/q38rdA-pool-$D | wc -l) $(date +%H:%M)" >> $R; done
kill $G; wait $G 2>/dev/null
export QA_EFFORT=high QA_KEY_FILE=~/.secrets/opencode_key
sc() { python3 eval/qa_score_mcq.py $1 runs/student/$2 $3 --url https://opencode.ai/inference/go/openai/v1 --model deepseek-v4.1-flash --parallel 8 2>&1 | tail -n 1 | cut -c1-250 >> $R; }
for D in moneyshow ivod alimeeting aishell4; do
  sc data/qa_s40_mcq2/$D q38rdA-pool-$D reports/pool_cal40/q38rdA-pool-$D.json
  [ -f reports/pool_cal40/q38rdB-pool-$D.json ] || sc data/qa_s40_mcq2/$D q38rdB-pool-$D reports/pool_cal40/q38rdB-pool-$D.json
  python3 eval/qa_cal.py data/qa_s40_mcq2/$D reports/pool_cal40/q38rdA-pool-$D.json reports/pool_cal40/q38rdB-pool-$D.json data/qa_s40_cal/$D >> $R 2>&1
done; echo "POOLCAL DONE $(date +%H:%M)" >> $R
for D in moneyshow ivod alimeeting aishell4; do for s in 1 2 3 4 5 6 7 8; do C=pool-rdsft1p1t9s$s-$D; sc data/qa_s40_cal/$D $C reports/pool_cal40/$C.json; done; done
echo "POOLCAL40 DONE $(date +%H:%M)" >> $R
