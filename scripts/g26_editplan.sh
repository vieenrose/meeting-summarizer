#!/usr/bin/env bash
# 2026-11-02 Gemma-4-26B-A4B zero-shot edit-plan compression with code budget 0.75 (eval/edit_plan.py), Haiku retention judge.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/g26.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
CUDA_VISIBLE_DEVICES=0,1 /home/luigi/llama.cpp-lfm3/build-cuda/bin/llama-server -m /media/big-disk-2/g26/gemma-4-26B_q4_0-it.gguf --jinja -ngl 99 \
  -c 32768 -np 4 --port 8631 > logs/g26_editplan_server.log 2>&1 & SV=$!
until curl -sf localhost:8631/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { log "g26 editplan server died"; exit 1; }; done
for D in msdev q12 ali20; do
  python3 eval/edit_plan.py --src runs/student/s5-$D-e4bOPD --out runs/student/ep75-$D-g26q4 --url http://127.0.0.1:8631/v1 --ratio 0.7 \
    --budget 0.75 --parallel 4 > logs/ep75-$D-g26q4.log 2>&1
  python3 -c "import json,glob;r=[json.load(open(f)) for f in glob.glob('runs/student/ep75-$D-g26q4/*.json')];print('$D ep75 ratio %.2f'%(sum(x['chars_out'] for x in r)/sum(x['chars_in'] for x in r)))" | tee -a $R
  python3 eval/judge_retention.py --orig runs/student/s5-$D-e4bOPD --short runs/student/ep75-$D-g26q4 --judge-url haiku --judge-model haiku --parallel 8 \
    --out reports/retention_haiku_ep75-$D-g26q4.json 2>&1 | tail -1 | tee -a $R
done
kill $SV; log "G26 EDITPLAN DONE"
