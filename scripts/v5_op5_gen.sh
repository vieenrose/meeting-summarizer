#!/usr/bin/env bash
# 2026-11-16 round 5 (docs/v5-round5-plan.md §3): on-policy rollouts of psent3n (merged + requantised artefact g0m, Gate 0)
# on the training pool, deployed compact format, one summary per part; then the exact user prompt of every part is dumped
# (DUMP_PROMPT_DIR, no request) so that sentence pairs train on the prompt the model really saw (carried titles included).
# usage: [TAG=op5] [N=32] [SEEDS="1 2 3 4"] [DOMS="..."] [PORT=8794] [GPU=0] [T=0.5] scripts/v5_op5_gen.sh
# Judged by scripts/v5_op5_contr.sh (q38). Format frozen 2026-11-16 (compact, 32k parts): every RD_* is set here, nothing is inherited (review finding).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
export RD_SENT_CHARS=36 RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=300 RD_LEN_CAP=1200
unset RD_CARRY RD_PLAN_TOPICS RD_PLAN_RANGE RD_HEAD_RANGE RD_SPREAD RD_SPREAD_TOPICS RD_PLAN_SPREAD RD_LEN_FILE RD_LEN_SCALE
TAG=${TAG:-op5}; N=${N:-32}; SEEDS=${SEEDS:-1 2 3 4}; DOMS=${DOMS:-moneyshow aishell4 alimeeting ivod ivodL60k}
PORT=${PORT:-8794}; GPU=${GPU:-0}; T=${T:-0.5}; M=${M:-/media/big-disk-2/v5g0/g0m-q4km.gguf}; R=reports/v5_$TAG.txt; LL=$HOME/llama.cpp-lfm3
CUDA_VISIBLE_DEVICES=$GPU $LL/build-cuda/bin/llama-server -m $M --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port $PORT > logs/rdb/srv_v5_$TAG-$PORT.log 2>&1 & S=$!
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $S 2>/dev/null || { echo "$TAG server died" >> $R; exit 1; }; done
for s in $SEEDS; do for d in $DOMS; do
  case $d in moneyshow) TR=data/moneyshow/transcripts;; aishell4) TR=data/aishell4/transcripts;; alimeeting) TR=data/alimeeting/transcripts;; ivod) TR=data/v2/transcripts;; ivodL60k) TR=data/v2/transcripts_t60k;; esac
  P=data/v5/n${N}k/$d; B=$P/budget_$TAG.json; C=$TAG-$d-s$s   # one budget file per tag: the name budget_{A}.json does not carry B / floor / cap / topics
  python3 distill/v5_budget_merge.py budget $P $TR $B >> $R
  A="--url http://127.0.0.1:$PORT/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --temperature $T --seed $s --split $P/split.json --transcripts $P/transcripts"
  RD_LEN_FILE=$B python3 eval/onepass_summary.py $A --out runs/v5parts/$C > logs/rdb/$C.out 2>&1
  # prompt dump: existing outputs are skipped before the dump, so --out is the (json-free) prompt dir; valid because the compact format has no RD_CARRY (prompt independent of earlier outputs)
  [ -z "$RD_CARRY" ] && RD_LEN_FILE=$B DUMP_PROMPT_DIR=runs/v5parts/$C.prompts python3 eval/onepass_summary.py $A --out runs/v5parts/$C.prompts >> logs/rdb/$C.out 2>&1
  echo "$(date +%H:%M) $C done $(ls runs/v5parts/$C | wc -l) parts $(ls runs/v5parts/$C.prompts | wc -l) prompts" >> $R
done; done
kill $S; wait $S 2>/dev/null
echo "$TAG GEN DONE port $PORT $(date +%H:%M)" >> $R
