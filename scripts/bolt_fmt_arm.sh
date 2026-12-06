#!/usr/bin/env bash
# 2026-11-13 one no-training format arm of Bolt Q4_K_M on dev + d3 score. Env RD_* is inherited (defaults 36 / 800 / 500).
# Usage: bolt_fmt_arm.sh TAG "EXTRA onepass flags ({D} = domain)" "ali20 msdev q12" "1 2 3 4" [PORT]
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
export RD_SENT_CHARS=${RD_SENT_CHARS:-36} RD_LEN_A=${RD_LEN_A:-800} RD_LEN_B=${RD_LEN_B:-500}
TAG=$1; EXTRA=$2; DOMS=$3; SEEDS=$4; PORT=${5:-8797}; R=reports/bolt_len_sweep.txt
LL=$HOME/llama.cpp-lfm3; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf
CUDA_VISIBLE_DEVICES=0 $LL/build-cuda/bin/llama-server -m $M --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port $PORT > logs/rdb/srv_$TAG.log 2>&1 & S=$!
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $S 2>/dev/null || { echo "$TAG server died" >> $R; exit 1; }; done
A=""
for s in $SEEDS; do for d in $DOMS; do
  case $d in msdev) SP=data/split_msdev.json; TR=data/moneyshow/transcripts;; q12) SP=data/split_rt_quick12.json; TR=data/v2/transcripts;; ali20) SP=data/split_ali20.json; TR=data/alimeeting/transcripts;; esac
  C=$TAG-$d-s$s
  python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model bolt --prose-rd --rd-plan --rd-grammar ${EXTRA//\{D\}/$d} --max-tokens 3000 --parallel 1 --seed $s --split $SP --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1
  echo "$(date +%H:%M) $(python3 eval/rd_shape.py $TR $C)" >> $R
  A="$A data/qa_s40_cal/$d runs/student/$C reports/dev_d3/$C.json"
done; done; kill $S; wait $S 2>/dev/null
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A >> $R 2>&1
echo "$TAG DONE $(date +%H:%M)" >> $R
