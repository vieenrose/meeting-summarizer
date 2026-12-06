#!/usr/bin/env bash
# 2026-11-12 Bolt 4GB pool samples, seeds 9-12 (G = 12), then d3-turbo scores for pair mining. GPU0 port 8798. Long IVOD = truncated 60k set.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
while kill -0 545270 2>/dev/null; do sleep 20; done
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; R=reports/bolt_pool_s912.txt
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $M --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port 8798 > logs/rdb/srv_boltpool_s912.log 2>&1 & G=$!
until curl -sf localhost:8798/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for S in 9 10 11 12; do for X in "moneyshow data/moneyshow/transcripts" "ivod data/v2/transcripts" "ivodL60k data/v2/transcripts_t60k" "alimeeting data/alimeeting/transcripts" "aishell4 data/aishell4/transcripts"; do read D TR <<< "$X"; C=pool-bolt4gbt5s$S-$D
  python3 eval/onepass_summary.py --url http://127.0.0.1:8798/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --temperature 0.5 --seed $S --split data/split_rdb_$D.json --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1
  echo "$(date +%H:%M) $(python3 eval/rd_shape.py $TR $C)" >> $R
done; done; kill $G; wait $G 2>/dev/null
echo "BOLT POOL S912 SAMPLED $(date +%H:%M)" >> $R
A=""; for S in 9 10 11 12; do for D in moneyshow ivod ivodL60k alimeeting aishell4; do A="$A data/qa_salpool_mcq2/$D runs/student/pool-bolt4gbt5s$S-$D reports/pool_d3/pool-bolt4gbt5s$S-$D.json"; done; done
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A > logs/pool_d3_s912.log 2>&1
echo "BOLT POOL S912 D3 SCORED $(date +%H:%M)" >> $R
