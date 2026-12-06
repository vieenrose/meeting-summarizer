#!/usr/bin/env bash
# LFM3-1.7B stage 1: LoRA SFT on the E2B agent rows (v6 reading rows + dense_mix_RC), merge, GGUF, Q4_0, KL, eval.
# GPU0 only; waits for the e2bP1 export (compress_editplan.sh) to leave GPU0.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/lfm3.txt; O=runs/lfm3; PY=~/.venvs/lfm3/bin/python
B=/media/big-disk-2/lfm3/LFM3-1.7B; W=/media/big-disk-2/lfm3; LC=/home/luigi/llama.cpp-lfm3; BIN=$LC/build-cuda/bin
export CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
until [ -f $B/model.safetensors ] || ls $B/*.safetensors >/dev/null 2>&1; do sleep 30; done
until grep -q "e2bP1 exported" reports/compress_dpo.txt && [ $(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits) -lt 4000 ]; do sleep 60; done
log "GPU0 free; SFT start"
T=sft1
[ -f $O/$T/epoch0/adapter_model.safetensors ] || $PY distill/lfm3_sft.py --base $B --rows data/train/agent_sft_rows_v6.jsonl data/train/dense_mix_RC.jsonl \
  --epochs 1 --lr 1e-4 --rank 32 --accum 16 --out $O/$T > $O/logs/sft_$T.log 2>&1 || { log "$T sft failed"; exit 1; }
log "$T $(grep 'val loss' $O/logs/sft_$T.log | tr '\n' ' ')"
$PY distill/lfm3_merge.py $B $O/$T/epoch0 $W/merged-$T > $O/logs/merge_$T.log 2>&1 || { log "merge failed"; exit 1; }
$PY $LC/convert_hf_to_gguf.py $W/merged-$T --outtype bf16 --outfile $W/$T-bf16.gguf > $O/logs/conv_$T.log 2>&1 || { log "convert failed"; exit 1; }
$BIN/llama-quantize $W/$T-bf16.gguf $O/$T-Q4_0.gguf Q4_0 > $O/logs/quant_$T.log 2>&1 || { log "quant failed"; exit 1; }
log "$T Q4_0 written $(du -h $O/$T-Q4_0.gguf | cut -f1)"
bash scripts/lfm3_eval.sh $T $O/$T-Q4_0.gguf
log "SFT1 DONE"
