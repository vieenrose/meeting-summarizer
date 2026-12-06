#!/usr/bin/env bash
# 2026-10-28: GPU0 was idle while E2B DPO samples on CPU -> SFT e4bC1 (compression rows + replay, same as e2bC1) from e4bOPD, export.
set -uo pipefail
cd /home/luigi/meeting-summarizer; R=reports/compress_dpo.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
T=e4bC1
CUDA_VISIBLE_DEVICES=0 $PY distill/sft_mobile_qat.py --base /dev/shm/mobile4-tf --init-lora runs/sft/e4bOPD/epoch1/qat_lora.safetensors \
  --rows data/train/compress_sft_e2b.jsonl --accum 16 --weight-fq off --epochs 2 --lr 5e-5 --val-sessions 4 --out runs/sft/$T > logs/sft_$T.log 2>&1 || { log "$T sft failed"; exit 1; }
log "$T $(grep 'val loss' logs/sft_$T.log | tail -2 | tr '\n' ' ')"
L=$(ls -d runs/sft/$T/epoch*/qat_lora.safetensors | tail -1)
CUDA_VISIBLE_DEVICES=0 $PY distill/gptq_mobile.py --base /dev/shm/mobile4-tf --lora $L --damp 0.001 --group 6 --out runs/mobile/gptq-$T > logs/gptq_$T.log 2>&1 || { log "$T gptq failed"; exit 1; }
LITERT_UNPACKED=/dev/shm/ltunpack/google4 /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --litert-lm $HOME/.venvs/litertlm/bin/litert-lm --mobile runs/mobile/gptq-$T --activation-type fp32 \
  --no-prefill-1024 --tflite-out runs/mobile/${T}_main.tflite --out runs/mobile/$T.litertlm > logs/inject_$T.log 2>&1 || { log "$T inject failed"; exit 1; }
/dev/shm/ltvenv/bin/python /dev/shm/litertlm-fork/contrib/mobile_fused_attention/python/rewrite_mobile_attention.py \
  runs/mobile/${T}_main.tflite runs/mobile/${T}_fused.tflite > logs/fuse_$T.log 2>&1 || { log "$T fuse failed"; exit 1; }
rm -f runs/mobile/${T}_main.tflite runs/mobile/$T.litertlm; rm -rf runs/mobile/$T.litertlm.dir; log "$T exported"
