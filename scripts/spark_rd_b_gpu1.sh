#!/bin/bash
# 2026-11-10 helper: second sampler for rdb2 on GPU1's free 3.9 GB (q38 of the peer keeps 28 GB). Small server (2 slots x 49k tokens),
# k from 7 downwards into the same raw dirs; scripts/spark_rd_b.sh skips existing outputs, fills sessions too long for this server, flattens and judges.
cd ~/meeting-summarizer; BIN=~/llama.cpp-lfm3/build-cuda/bin; export RD_SENT_CHARS=36
CUDA_VISIBLE_DEVICES=1 $BIN/llama-server -m ~/spark-rd/spark-rdsft10.gguf --jinja -ngl 999 -c 98304 --parallel 2 --no-context-shift --reasoning off --port 8799 > logs/rdb/srv_gpu1.log 2>&1 & G=$!
until curl -sf localhost:8799/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { echo "server died"; exit 1; }; done
for k in 3 2; do for s in aishell4:data/aishell4/transcripts alimeeting:data/alimeeting/transcripts ivod:data/v2/transcripts moneyshow:data/moneyshow/transcripts; do D=${s%%:*}; C=rdb2-$D-s$k
  [ -s reports/spark/$C-flat.json ] || [ -d runs/student/$C-flat ] && continue
  python3 eval/onepass_summary.py --url http://127.0.0.1:8799/v1 --model spark --prose-rd --rd-grammar --max-tokens 3000 --parallel 2 --temperature 0.7 --seed $((k+11)) --split data/split_rdb_$D.json --transcripts ${s#*:} --out runs/student/${C}raw > logs/rdb/$C.gpu1.out 2>&1
done; done; kill $G; wait $G 2>/dev/null; echo "GPU1 helper done"
