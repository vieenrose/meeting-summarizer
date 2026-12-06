#!/usr/bin/env bash
set -uo pipefail; cd /home/luigi/meeting-summarizer; R=reports/night_v2.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
PATH=$HOME/.venvs/litertlm/bin:$PATH LITERT_UNPACKED=/dev/shm/ltunpack/google4 /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile runs/mobile/gptq-e4bC --activation-type fp32 \
  --no-prefill-1024 --tflite-out runs/mobile/e4bC_main.tflite --out runs/mobile/e4bC.litertlm > logs/inject_e4bC.log 2>&1 && log "e4bC injected (pre)" || log "e4bC inject failed (pre)"
