#!/usr/bin/env bash
# 2026-11-12 Bolt 4GB on-policy samples on the 220 pool meetings (temperature 0.5 (0.9 gave stray tokens and meta comments), seeds 1-4, RD grammar + plan) for MCQ-scored pair mining (DPO/RL data).
# GPU0, port 8798. Generation only; scoring is a separate step (judge q38 on GPU1).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; R=reports/bolt_pool_sample.txt; mkdir -p logs/rdb
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $M --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port 8798 > logs/rdb/srv_boltpool.log 2>&1 & G=$!
until curl -sf localhost:8798/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for S in 1 2 3 4; do for X in "moneyshow data/moneyshow/transcripts" "ivod data/v2/transcripts" "ivodL data/v2/transcripts" "alimeeting data/alimeeting/transcripts" "aishell4 data/aishell4/transcripts"; do read D TR <<< "$X"; C=pool-bolt4gbt5s$S-$D
  python3 eval/onepass_summary.py --url http://127.0.0.1:8798/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --temperature 0.5 --seed $S --split data/split_rdb_$D.json --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1
  echo "$(date +%H:%M) $(python3 eval/rd_shape.py $TR $C)" >> $R
done; done; kill $G; wait $G 2>/dev/null
echo "BOLT POOL DONE $(date +%H:%M)" >> $R
