#!/usr/bin/env bash
# 2026-11-06 coverage of the zero-shot candidates vs LFM3 p500f1 on MS-dev/q12/ali20, same local Qwen3.8-27B judge for all. GPU0.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/coverage_candidates.txt; O=reports/coverage; mkdir -p $O
CUDA_VISIBLE_DEVICES=0 ~/ninfer/build/apps/ninfer-serve ~/models/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --host 127.0.0.1 --port 8760 --max-context 8192 --kv-capacity auto --max-concurrency 8 --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --model-id q38 > logs/coverage_q38.log 2>&1 & Q=$!
until curl -sf localhost:8760/v1/models >/dev/null; do sleep 5; kill -0 $Q 2>/dev/null || { echo "q38 died" >> $R; echo "COVERAGE DONE" >> $R; exit 1; }; done
J() { python3 eval/judge_prose.py --units --candidate runs/student/$1 --split $2 --gold $3 --judge-url http://127.0.0.1:8760/v1 --judge-model q38 --parallel 8 --out $O/$1.json 2>&1 | tail -n 1 >> $R; }
for M in sparkf1.7B sparkf4B doryl2 doryl4; do
  J $M-msdev data/split_msdev.json runs/v2/ms-gold-dev; J $M-q12 data/split_rt_quick12.json runs/v2/w4000; J $M-ali20 data/split_ali20.json runs/v2/ali-gold
done
J d5f-p500f1-msdev-s1 data/split_msdev.json runs/v2/ms-gold-dev; J d5f-p500f1-q12-s1 data/split_rt_quick12.json runs/v2/w4000; J d5f-p500f1-ali20-s1 data/split_ali20.json runs/v2/ali-gold
kill $Q; echo "COVERAGE DONE" >> $R
