#!/usr/bin/env bash
# 2026-11-12 user: meetings over 64K are truncated to 60k tokens (scripts/truncate_60k.py), questionnaire adjusted.
# Samples the 8 truncated IVOD meetings with Bolt (4 seeds, T 0.5, GPU0 port 8798), then MCQ + contradiction with q38.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500
BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; M=/media/big-disk-2/bolt4gb/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf; R=reports/bolt_pool_t60k.txt; PORT=8798; D=ivodL60k; TR=data/v2/transcripts_t60k
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $M --jinja -ngl 999 -c 0 --parallel 1 --no-context-shift --reasoning off --port $PORT > logs/rdb/srv_boltpool_t60k.log 2>&1 & G=$!
until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died" >> $R; exit 1; }; done
for S in 1 2 3 4; do C=pool-bolt4gbt5s$S-$D
  python3 eval/onepass_summary.py --url http://127.0.0.1:$PORT/v1 --model bolt --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 1 --temperature 0.5 --seed $S --split data/split_rdb_$D.json --transcripts $TR --out runs/student/$C > logs/rdb/$C.out 2>&1
  echo "$(date +%H:%M) $(python3 eval/rd_shape.py $TR $C) | errors $(grep -c ERROR logs/rdb/$C.out)" >> $R
done; kill $G; wait $G 2>/dev/null
for S in 1 2 3 4; do C=pool-bolt4gbt5s$S-$D
  QA_THINK=1 python3 eval/qa_score_mcq.py data/qa_salpool_mcq2/$D runs/student/$C reports/pool_mcq/$C.json --url http://127.0.0.1:8791/v1 --model q38 --parallel 4 > logs/rdb/mcq-$C.out 2>&1
  QA_THINK=1 python3 eval/mcq_fix_unparsed.py reports/pool_mcq/$C.json data/qa_salpool_mcq2/$D >> logs/rdb/mcq-$C.out 2>&1
  echo "$(date +%H:%M) $(grep -a '^mcq' logs/rdb/mcq-$C.out | tail -n 1 | cut -c1-220)" >> $R
  python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat > /dev/null 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split data/split_rdb_$D.json --transcripts $TR --out reports/pool_contr/$C.json > logs/rdb/contr-$C.out 2>&1
  echo "$(date +%H:%M) $(tail -n 1 logs/rdb/contr-$C.out | cut -c1-220)" >> $R
done
echo "BOLT POOL T60K DONE $(date +%H:%M)" >> $R
