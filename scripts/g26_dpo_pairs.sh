#!/usr/bin/env bash
# 2026-11-02 edit-plan DPO pairs from Gemma-4-26B-A4B (QAT Q4_0 GGUF, 2 GPUs): k=4 samples/chunk on 240 train chunks, Haiku retention.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/g26.txt
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
CUDA_VISIBLE_DEVICES=0,1 /home/luigi/llama.cpp-lfm3/build-cuda/bin/llama-server -m /media/big-disk-2/g26/gemma-4-26B_q4_0-it.gguf --jinja -ngl 99 \
  -c 32768 -np 4 --port 8631 > logs/g26_pairs_server.log 2>&1 & SV=$!
until curl -sf localhost:8631/v1/models >/dev/null; do sleep 5; kill -0 $SV 2>/dev/null || { log "g26 pairs server died"; exit 1; }; done
python3 distill/edit_plan_dpo_pairs.py --url http://127.0.0.1:8631/v1 --k 4 --n-chunks 240 --parallel 4 \
  --samples data/train/ep_samples_g26.jsonl --out data/train/ep_dpo_g26.jsonl 2>&1 | tail -2 | tee -a $R
kill $SV; log "G26 PAIRS DONE"
