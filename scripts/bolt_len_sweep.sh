#!/usr/bin/env bash
# 2026-11-12 no-training length-control baseline for Bolt Q4_K_M: sweep the RD length target on dev, 4 seeds, d3 score.
# Any trained arm must beat these at matched length. Usage: bolt_len_sweep.sh "600:375 1100:700" "1 2 3 4" [PORT]
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36
ARMS=$1; SEEDS=$2; PORT=${3:-8797}; R=reports/bolt_len_sweep.txt
LL=$HOME/llama.cpp-lfm3; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf
CUDA_VISIBLE_DEVICES=0 $LL/build-cuda/bin/llama-server -m $M --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port $PORT > logs/rdb/srv_lensweep.log 2>&1 & S=$!
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $S 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
A=""
for arm in $ARMS; do export RD_LEN_A=${arm%:*} RD_LEN_B=${arm#*:}
for s in $SEEDS; do for d in ali20 msdev q12; do
  case $d in msdev) SP=data/split_msdev.json; TR=data/moneyshow/transcripts;; q12) SP=data/split_rt_quick12.json; TR=data/v2/transcripts;; ali20) SP=data/split_ali20.json; TR=data/alimeeting/transcripts;; esac
  C=bolt4gbL$RD_LEN_A-$d-s$s
  python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --seed $s --split $SP --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1
  echo "$(date +%H:%M) $(python3 eval/rd_shape.py $TR $C)" >> $R
  A="$A data/qa_s40_cal/$d runs/student/$C reports/dev_d3/$C.json"
done; done; done; kill $S; wait $S 2>/dev/null
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A >> $R 2>&1
echo "LEN SWEEP DONE $(date +%H:%M)" >> $R
