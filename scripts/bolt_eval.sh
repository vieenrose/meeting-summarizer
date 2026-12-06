#!/usr/bin/env bash
set -uo pipefail
cd /home/luigi/meeting-summarizer; PY=~/.venvs/vllm/bin/python; export CUDA_VISIBLE_DEVICES=0
B=/media/big-disk-2/bolt/mobile4-bolt; R=reports/bolt.txt
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
L=$(ls -d runs/sft/boltOPD/epoch*/qat_lora.safetensors | tail -1)
$PY distill/export_mobile.py --base $B --lora $L --ref-config /media/big-disk-2/bolt/bf16 --tmp /media/big-disk-2/bolt/tmp --gguf-out /media/big-disk-2/bolt/boltOPD.gguf \
  > logs/export_boltOPD.log 2>&1 || { log "boltOPD gguf failed"; exit 1; }
L4=$(ls -d runs/sft/e4bOPD/epoch*/qat_lora.safetensors | tail -1)
[ -f /media/big-disk-2/bolt/e4bOPD.gguf ] || $PY distill/export_mobile.py --base /dev/shm/mobile4-tf --lora $L4 --ref-config google/gemma-4-E4B-it \
  --tmp /media/big-disk-2/bolt/tmp --gguf-out /media/big-disk-2/bolt/e4bOPD.gguf > logs/export_e4bOPD_gguf.log 2>&1 || log "e4bOPD gguf failed"
bash scripts/lfm3_eval.sh boltOPD /media/big-disk-2/bolt/boltOPD.gguf
[ -f /media/big-disk-2/bolt/e4bOPD.gguf ] && bash scripts/lfm3_eval.sh e4bOPDg /media/big-disk-2/bolt/e4bOPD.gguf
log "BOLT FT DONE"
