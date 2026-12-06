#!/usr/bin/env bash
# 2026-11-15 phone-cost rewrite (short excerpts 10,45; ~2.3x fewer tokens) on GPU0 after psent2L eval: base + psent2L, d3 on GPU0,
# then q38 contradiction on the shared q38 server (GPU1, port 8791).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; LL=$HOME/llama.cpp-lfm3; R=reports/v5_nsweep.txt
CUDA_VISIBLE_DEVICES=0 $LL/build-cuda/bin/llama-server -m $M --jinja -ngl 999 -c 32768 --parallel 4 --reasoning off --port 8799 > logs/v5dpo/srv_rwm.log 2>&1 & S=$!
until curl -sf localhost:8799/health >/dev/null; do sleep 5; kill -0 $S 2>/dev/null || { echo "rwm server died" >> $R; exit 1; }; done
A=""; L=""
for src in bolt32T24; do for d in ali20 msdev q12; do
  case $d in msdev) TR=data/moneyshow/transcripts;; q12) TR=data/v2/transcripts;; ali20) TR=data/alimeeting/transcripts;; esac
  for s in 1 2 3 4; do
    C=${src}rwm-n32k-$d-s$s
    python3 distill/v5_check_rewrite.py runs/student/$src-n32k-$d-s$s runs/student/$C $TR --span 20,90 >> logs/v5dpo/rwm.log 2>&1
    echo "$(date +%H:%M) $(tail -1 logs/v5dpo/rwm.log) | $(python3 eval/rd_shape.py $TR $C)" >> $R
    A="$A data/qa_s40_cal/$d runs/student/$C reports/dev_d3/$C.json"; L="$L $C"
  done
done; done
kill $S; wait $S
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A >> $R 2>&1
echo "V5 RWC DONE $(date +%H:%M)" >> $R
