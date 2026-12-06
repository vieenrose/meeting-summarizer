#!/usr/bin/env bash
# 2026-11-16 round 5 (docs/v5-round5-plan.md §6): one arm on dev+ = dev (msdev q12 ali20) + meetings never seen by Bolt
# (dpivod dpali dpa4, scripts/v5_devplus.py), compact format, T 0.2 (default of onepass_summary.py).
# Same chain as v5_lora_eval.sh (parts -> merge by code -> shape), its own report so that the nsweep watchers ignore it;
# q38 contradiction by scripts/v5_dp_contr.sh TAG (started here), d3 coverage on the 3 sets that have a questionnaire.
# BTAG=name: budget file name when several instances of the same TAG run in parallel (one per seed).
# usage: [LORA=lora.gguf] [BTAG=x] scripts/v5_dp_eval.sh TAG MODEL.gguf [SEEDS="1 2 3 4"] [PORT=8797] [GPU=0] [SETS="msdev q12 ali20 dpivod dpali dpa4"] [N=32]
# Runs are named TAG-n{N}k-{set}-s{seed} (runs/student, reports/v5_contr, reports/dev_d3) = the names eval/arm_boot.py reads.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
export RD_SENT_CHARS=36 RD_LO_FLOOR=2 RD_MEET_TOPICS=3,6 RD_LEN_A=500 RD_LEN_B=250 RD_PART_FLOOR=300 RD_LEN_CAP=1200   # nothing inherited from the caller (review finding)
unset RD_CARRY RD_PLAN_TOPICS RD_PLAN_RANGE RD_HEAD_RANGE RD_SPREAD RD_SPREAD_TOPICS RD_PLAN_SPREAD RD_LEN_FILE RD_LEN_SCALE   # format frozen 2026-11-16 (P0e closed): compact, 32k parts, no front-loading lever
TAG=$1; M=$2; SEEDS=${3:-1 2 3 4}; PORT=${4:-8797}; GPU=${5:-0}; SETS=${6:-msdev q12 ali20 dpivod dpali dpa4}; N=${7:-32}; R=reports/v5_dp.txt
. scripts/v5_dp_sets.sh; LL=$HOME/llama.cpp-lfm3; mkdir -p reports/dev_d3 logs/rdb
echo "$(date +%H:%M) $TAG start: model $M lora ${LORA:-none} seeds $SEEDS sets $SETS n${N}k" >> $R
if [ -n "$NOCONTR" ]; then true & W=$!; else scripts/v5_dp_contr.sh $TAG > /dev/null 2>&1 & W=$!; fi   # NOCONTR=1: generate only, judge later with scripts/v5_dp_contr.sh TAG
CUDA_VISIBLE_DEVICES=$GPU $LL/build-cuda/bin/llama-server -m $M ${LORA:+--lora $LORA} --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port $PORT > logs/rdb/srv_v5dp_$TAG.log 2>&1 & S=$!
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $S 2>/dev/null || { echo "$TAG server died" >> $R; kill $W; exit 1; }; done
A=""
for s in $SEEDS; do for d in $SETS; do   # seed outer: every set has seed 1 before any set has seed 2 (partial runs stay usable)
  dp_set $d; P=data/v5/n${N}k/$d; B=$P/budget_${BTAG:-$TAG}.json; C=$TAG-n${N}k-$d-s$s
  python3 distill/v5_budget_merge.py budget $P $TR $B > /dev/null
  RD_LEN_FILE=$B python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --seed $s --split $P/split.json --transcripts $P/transcripts --out runs/v5parts/$C > logs/rdb/$C.out 2>&1
  python3 distill/v5_budget_merge.py merge $P runs/v5parts/$C runs/student/$C > /dev/null
  echo "$(date +%H:%M) $(python3 eval/rd_shape.py $TR $C)" >> $R
  [ -n "$QD" ] && A="$A $QD runs/student/$C reports/dev_d3/$C.json"
done; done; kill $S; wait $S 2>/dev/null
echo "$TAG GEN DONE $(date +%H:%M)" >> $R
[ -n "$A" ] && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPU ~/.venvs/d3/bin/python eval/qa_score_d3.py $A 2>&1 | grep "^d3\|out of memory" >> $R
wait $W; echo "$TAG DP DONE $(date +%H:%M)" >> $R
