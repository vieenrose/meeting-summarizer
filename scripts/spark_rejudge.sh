#!/usr/bin/env bash
# 2026-11-07 Re-judge Spark arms' coverage after the judge fix (6000 tokens, salvage). Old reports: reports/coverage_pre_salvage.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub; R=reports/spark_rejudge.txt
CUDA_VISIBLE_DEVICES=1 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8791 --max-context 16384 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/rejudge_q38.log 2>&1 & Q=$!
until curl -sf localhost:8791/v1/models >/dev/null; do sleep 5; kill -0 $Q 2>/dev/null || { echo q38 died >> $R; exit 1; }; done
for A in sparkf1.7B sparkf4B sparks-s2k spn; do
 for S in "msdev data/split_msdev.json runs/v2/ms-gold-dev" "q12 data/split_rt_quick12.json runs/v2/w4000" "ali20 data/split_ali20.json runs/v2/ali-gold"; do read P SP GO <<< "$S"; C=$A-$P
  python3 eval/judge_prose.py --units --candidate runs/student/$C --split $SP --gold $GO --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R
 done
done; kill $Q; echo REJUDGE DONE >> $R
