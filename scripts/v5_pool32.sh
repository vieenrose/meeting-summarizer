#!/usr/bin/env bash
# 2026-11-13 v5 step 4 data: Bolt 4GB own summaries per part (N = 32k, length 1x, 3-6 topics) on the training pool,
# 4 seeds at T 0.5, to be judged per sentence (q38) and repaired with supported Opus units. No dev scoring here.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
export RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; PORT=${PORT:-8796}; GPU=${GPU:-0}; R=reports/v5_pool32.txt
SEEDS=${SEEDS:-1 2 3 4}; DOMS=${DOMS:-moneyshow aishell4 alimeeting ivod ivodL60k}
LL=$HOME/llama.cpp-lfm3
CUDA_VISIBLE_DEVICES=$GPU $LL/build-cuda/bin/llama-server -m $M --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port $PORT > logs/rdb/srv_v5_pool32.log 2>&1 & S=$!
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $S 2>/dev/null || { echo "pool32 server died" >> $R; exit 1; }; done
for s in $SEEDS; do for d in $DOMS; do
  case $d in moneyshow) TR=data/moneyshow/transcripts;; aishell4) TR=data/aishell4/transcripts;; alimeeting) TR=data/alimeeting/transcripts;; ivod) TR=data/v2/transcripts;; ivodL60k) TR=data/v2/transcripts_t60k;; esac
  P=data/v5/n32k/$d; B=$P/budget_800.json
  [ -f $B ] || python3 distill/v5_budget_merge.py budget $P $TR $B >> $R
  C=pool32-$d-s$s
  RD_LEN_FILE=$B python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --temperature 0.5 --seed $s --split $P/split.json --transcripts $P/transcripts --out runs/v5parts/$C > logs/rdb/$C.out 2>&1
  echo "$(date +%H:%M) $C done $(ls runs/v5parts/$C | wc -l) parts" >> $R
done; done
kill $S; wait $S 2>/dev/null
echo "POOL32 DONE $(date +%H:%M)" >> $R
