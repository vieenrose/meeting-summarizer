#!/usr/bin/env bash
# 2026-11-03 chain2: after chain1 generation (T=0.2 sample), add 2 more teacher samples (T=0.7, seeds 1,2) per train transcript for rejection sampling. Servers :8636/:8637 from chain1 are reused.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
need() { until [ "$(ls $1 2>/dev/null | wc -l)" -ge "$2" ]; do sleep 30; done; }
need runs/teacher/q38-p500-train-ms 53; need runs/teacher/q38-p500-train-ali 217; need runs/teacher/q38-p500-train-ivod 169
sleep 60
G() { python3 eval/onepass_summary.py --url http://127.0.0.1:$1/v1 --model q38 --prose500 --max-tokens 1200 --parallel 3 --temperature 0.7 --seed $5 --split $2 --transcripts $3 --out $4; }
for s in 1 2; do
  ( G 8636 data/split_1ptrain_ms.json data/moneyshow/transcripts runs/teacher/q38-p500-train-ms-s$s 8636 $s
    G 8636 data/split_1ptrain_ali.json data/alimeeting/transcripts runs/teacher/q38-p500-train-ali-s$s 8636 $s ) &
  G 8637 data/split_1ptrain_ivod.json data/v2/transcripts runs/teacher/q38-p500-train-ivod-s$s 8637 $s
  wait
done
echo "K3 GEN DONE"
