#!/usr/bin/env bash
# 2026-11-02 Gemma-4-12B: edit-plan budget 0.75 zero-shot (g12q4) vs BF16 LoRA DPO (dpo1), Haiku retention judge, 3 domains.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/g26.txt; G=/media/big-disk-2/g12
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
[ -f $G/dpo1-lora.gguf ] || ~/.venvs/lfm3/bin/python ~/llama.cpp-lfm3/convert_lora_to_gguf.py --base $G/bf16 --outfile $G/dpo1-lora.gguf $G/dpo1 > logs/g12_lora_convert.log 2>&1 || { log "g12 lora convert failed"; exit 1; }
for ARM in "g12q4 " "g12dpo1 --lora $G/dpo1-lora.gguf"; do read T L <<< "$ARM"
  CUDA_VISIBLE_DEVICES=0,1 /home/luigi/llama.cpp-lfm3/build-cuda/bin/llama-server -m $G/gemma-4-12b-it-qat-q4_0.gguf $L --jinja -ngl 99 \
    -c 32768 -np 4 --port 8632 > logs/g12_editplan_server.log 2>&1 & SV=$!
  until curl -sf localhost:8632/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { log "g12 editplan server died ($T)"; exit 1; }; done
  for D in msdev q12 ali20; do
    python3 eval/edit_plan.py --src runs/student/s5-$D-e4bOPD --out runs/student/ep75-$D-$T --url http://127.0.0.1:8632/v1 --ratio 0.7 \
      --budget 0.75 --parallel 4 > logs/ep75-$D-$T.log 2>&1
    python3 -c "import json,glob;r=[json.load(open(f)) for f in glob.glob('runs/student/ep75-$D-$T/*.json')];print('$T $D ep75 ratio %.2f'%(sum(x['chars_out'] for x in r)/sum(x['chars_in'] for x in r)))" | tee -a $R
    python3 eval/judge_retention.py --orig runs/student/s5-$D-e4bOPD --short runs/student/ep75-$D-$T --judge-url haiku --judge-model haiku --parallel 8 \
      --out reports/retention_haiku_ep75-$D-$T.json 2>&1 | tail -1 | tee -a $R
  done
  kill $SV; wait $SV
done
log "G12 DPO EDITPLAN DONE"
