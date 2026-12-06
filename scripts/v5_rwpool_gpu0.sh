#!/usr/bin/env bash
# 2026-11-15: long-excerpt check+rewrite of Bolt pool parts (pool32, 5 domains x 4 seeds) on GPU0 -> DPO pairs (orig vs rewritten).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; LL=$HOME/llama.cpp-lfm3; R=reports/v5_rwpool.txt
CUDA_VISIBLE_DEVICES=0 $LL/build-cuda/bin/llama-server -m $M --jinja -ngl 999 -c 65536 --parallel 8 --reasoning off --port 8798 > logs/v5dpo/srv_rwpool.log 2>&1 & S=$!
until curl -sf localhost:8798/health >/dev/null; do sleep 5; kill -0 $S 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for s in 1 2 3 4; do for d in ivod moneyshow alimeeting aishell4 ivodL60k; do
  python3 distill/v5_check_rewrite.py runs/v5parts/pool32-$d-s$s runs/v5parts/pool32rw-$d-s$s data/v5/n32k/$d/transcripts --bolt http://127.0.0.1:8798 --par 8 --skip-done >> logs/v5dpo/rwpool.log 2>&1
  echo "$(date +%H:%M) $(tail -1 logs/v5dpo/rwpool.log)" >> $R
done; done
kill $S; wait $S; echo "RWPOOL DONE $(date +%H:%M)" >> $R
