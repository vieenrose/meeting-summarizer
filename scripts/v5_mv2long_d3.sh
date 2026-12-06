#!/usr/bin/env bash
# 2026-11-16: d3 coverage of mobile-v2 at FULL length on the long sets (OOM at 13:59 next to a Bolt server) -> contradicted / 1000 chars
# on the long sets in eval/arm_boot.py. Waits for the dev+ judgement of g0mc (scripts/q38_gpu0.sh) to free GPU0.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
until grep -q "g0mc CONTR DONE" reports/v5_dp_contr.txt; do sleep 60; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -lt 3000 ]; do sleep 30; done
A=""; for d in mslong alilong ivlong; do A="$A data/v5long/qa_$d runs/student/s5-$d-e4bOPD reports/dev_d3/s5-$d-e4bOPD.json"; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A --qchunk 5 2>&1 | grep "^d3\|out of memory"
echo "MV2 LONG D3 DONE $(date +%H:%M)"
