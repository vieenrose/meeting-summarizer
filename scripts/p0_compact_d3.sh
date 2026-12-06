#!/usr/bin/env bash
# 2026-11-16 the d3 questionnaire scoring inside v5_lora_eval.sh ran out of memory on GPU0 (3 Bolt servers + 16 GB d3 load) for ps3nc / pbc.
# Wait for both compact queues to end, then score every compact run (std + long sets).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
R=reports/p0_compact.txt
for p in 2346429 2352764; do while kill -0 $p 2>/dev/null; do sleep 60; done; done
A=""
for t in ps3nc pbc; do for d in q12 msdev ali20; do for s in 1 2 3 4; do C=$t-n32k-$d-s$s; A="$A data/qa_s40_cal/$d runs/student/$C reports/dev_d3/$C.json"; done; done
  for d in ivlong mslong alilong; do for s in 1 2 3 4; do C=${t}L-n32k-$d-s$s; A="$A data/v5long/qa runs/student/$C reports/dev_d3/$C.json"; done; done; done
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A 2>&1 | grep "^d3" >> $R
echo "COMPACT D3 DONE $(date +%H:%M)" >> $R
