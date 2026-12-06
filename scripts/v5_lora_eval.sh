#!/usr/bin/env bash
# 2026-11-13 v5 plan step 1: part-size sweep for one model, dev sets, equal total length (budget shared by tokens, floor 400).
# Each part summarised alone (RD prompt + grammar), sections merged by code, d3 scored on the whole-meeting questionnaire.
# v5_nsweep2: same + 7th arg domain list (msdev3 = 3 concatenated msdev meetings, 2026-11-13)
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
export RD_SENT_CHARS=${RD_SENT_CHARS:-36} RD_LEN_A=${RD_LEN_A:-800} RD_LEN_B=${RD_LEN_B:-500}
TAG=$1; M=$2; NS=$3; SEEDS=$4; PORT=${5:-8797}; GPU=${6:-0}; DOMS=${7:-ali20 msdev q12}; R=reports/v5_nsweep.txt
LL=$HOME/llama.cpp-lfm3
CUDA_VISIBLE_DEVICES=$GPU $LL/build-cuda/bin/llama-server -m $M ${LORA:+--lora $LORA} --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port $PORT > logs/rdb/srv_v5_$TAG.log 2>&1 & S=$!
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $S 2>/dev/null || { echo "$TAG server died" >> $R; exit 1; }; done
A=""
for N in $NS; do for d in $DOMS; do
  case $d in mslong|alilong|ivlong) TR=data/v5long/transcripts;; msdev3) TR=data/v5cat/transcripts;; msdev) TR=data/moneyshow/transcripts;; q12) TR=data/v2/transcripts;; ali20) TR=data/alimeeting/transcripts;; esac
  P=data/v5/n${N}k/$d; B=data/v5/n${N}k/$d/budget_${RD_LEN_A}.json
  python3 distill/v5_budget_merge.py budget $P $TR $B >> $R
  for s in $SEEDS; do
    C=$TAG-n${N}k-$d-s$s
    RD_LEN_FILE=$B python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --seed $s --split $P/split.json --transcripts $P/transcripts --out runs/v5parts/$C > logs/rdb/$C.out 2>&1
    python3 distill/v5_budget_merge.py merge $P runs/v5parts/$C runs/student/$C >> $R
    echo "$(date +%H:%M) $(python3 eval/rd_shape.py $TR $C)" >> $R
    QD=data/qa_s40_cal/$d; [ $d = msdev3 ] && QD=data/v5cat/qa; case $d in *long) QD=data/v5long/qa;; esac; A="$A $QD runs/student/$C reports/dev_d3/$C.json"
  done
done; done; kill $S; wait $S 2>/dev/null
CUDA_VISIBLE_DEVICES=$GPU ~/.venvs/d3/bin/python eval/qa_score_d3.py $A >> $R 2>&1
echo "$TAG NSWEEP DONE $(date +%H:%M)" >> $R
