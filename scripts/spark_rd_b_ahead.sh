#!/bin/bash
# 2026-11-10 the q38 judge (GPU1) is the bottleneck of scripts/spark_rd_b.sh, its sampler on 8793 (GPU0) idles during `wait $J`.
# Sample the later passes ahead on that same server; the main script skips existing outputs, then flattens and judges.
cd ~/meeting-summarizer; export RD_SENT_CHARS=36
for k in 7 6 5 4 3 2; do for s in moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts; do D=${s%%:*}; C=rdb2-$D-s$k
  [ -d runs/student/$C-flat ] && continue
  python3 eval/onepass_summary.py --url http://127.0.0.1:8793/v1 --model spark --prose-rd --rd-grammar --max-tokens 3000 --parallel 4 --temperature 0.7 --seed $((k+11)) --split data/split_rdb_$D.json --transcripts ${s#*:} --out runs/student/${C}raw > logs/rdb/$C.ahead.out 2>&1
done; done; echo "ahead done $(date -u +%H:%M)"
