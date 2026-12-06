#!/usr/bin/env bash
# 2026-10-30 Bolt-E4B FT on the recalibrated mobile base, same lineage as E4B OPD1: RC (dense list, init v1s1 LoRA
# transferred from Google E4B) -> OPD (kd on opd_mix_e4b) -> exact-integer GGUF -> lfm3_eval protocol on q12/ali20/MS-dev.
# E4B OPD1 is re-exported to GGUF and evaluated with the same protocol as the fair reference.
set -uo pipefail
cd /home/luigi/meeting-summarizer; PY=~/.venvs/vllm/bin/python; export CUDA_VISIBLE_DEVICES=0
B=/media/big-disk-2/bolt/mobile4-bolt; R=reports/bolt.txt
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
gpu() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 3000 ]; do sleep 60; done; }
gpu; $PY distill/sft_mobile_qat.py --base $B --init-lora runs/sft/mobile4/lora-v1s1/epoch0/qat_lora.safetensors \
  --rows data/train/dense_mix_RC.jsonl --epochs 1 --lr 5e-5 --accum 16 --weight-fq off --out runs/sft/boltRC > logs/sft_boltRC.log 2>&1 \
  || { log "boltRC sft failed"; exit 1; }
log "boltRC $(grep 'val loss' logs/sft_boltRC.log | tail -1)"
gpu; $PY distill/sft_mobile_qat.py --base $B --init-lora runs/sft/boltRC/epoch0/qat_lora.safetensors --rows data/train/opd_mix_e4b.jsonl \
  --accum 16 --weight-fq off --epochs 2 --lr 5e-5 --val-sessions 1 --kd-weight 1.0 --kd data/train/opd_mix_e4b.kd.pt \
  --out runs/sft/boltOPD > logs/sft_boltOPD.log 2>&1 || { log "boltOPD sft failed"; exit 1; }
log "boltOPD $(grep 'val loss' logs/sft_boltOPD.log | tail -1)"
L=$(ls -d runs/sft/boltOPD/epoch*/qat_lora.safetensors | tail -1)
$PY distill/export_mobile.py --base $B --lora $L --ref-config /media/big-disk-2/bolt/bf16 --tmp /media/big-disk-2/bolt/tmp --gguf-out /media/big-disk-2/bolt/boltOPD.gguf \
  > logs/export_boltOPD.log 2>&1 || { log "boltOPD gguf failed"; exit 1; }
L4=$(ls -d runs/sft/e4bOPD/epoch*/qat_lora.safetensors | tail -1)
[ -f /media/big-disk-2/bolt/e4bOPD.gguf ] || $PY distill/export_mobile.py --base /dev/shm/mobile4-tf --lora $L4 --ref-config google/gemma-4-E4B-it \
  --tmp /media/big-disk-2/bolt/tmp --gguf-out /media/big-disk-2/bolt/e4bOPD.gguf > logs/export_e4bOPD_gguf.log 2>&1 || log "e4bOPD gguf failed"
bash scripts/lfm3_eval.sh boltOPD /media/big-disk-2/bolt/boltOPD.gguf
[ -f /media/big-disk-2/bolt/e4bOPD.gguf ] && bash scripts/lfm3_eval.sh e4bOPDg /media/big-disk-2/bolt/e4bOPD.gguf
log "BOLT FT DONE"
