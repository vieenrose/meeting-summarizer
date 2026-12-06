#!/usr/bin/env bash
# Mobile round 2: float LoRA trained on top of the round-1 GPTQ integers, then GPTQ again;
# inject into Google's .litertlm (fp32 GPU activations) and evaluate on IVOD 38 with LiteRT-LM.
set -uo pipefail
cd /home/luigi/meeting-summarizer
PY=~/.venvs/vllm/bin/python
while pgrep -f "sft_mobile_qat" >/dev/null; do sleep 60; done
grep "val loss" logs/sft_mobile_r2.log
L=runs/sft/mobile/lora-r2/epoch0/qat_lora.safetensors
[ -f $L ] || { echo "no round-2 LoRA"; exit 1; }
CUDA_VISIBLE_DEVICES=0 $PY distill/gptq_mobile.py --base /dev/shm/mobile-gptq-d001 --lora $L --damp 0.001 --out /dev/shm/mobile-gptq-r2 > logs/gptq_mobile_r2.log 2>&1
grep "val loss" logs/gptq_mobile_r2.log
/dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile /dev/shm/mobile-gptq-r2 --activation-type fp32 --out /dev/shm/mgptqr2f32.litertlm 2>&1 | tail -1
mkdir -p /dev/shm/litert-models-mgptqr2f32; ln -sf /dev/shm/mgptqr2f32.litertlm /dev/shm/litert-models-mgptqr2f32/model.litertlm
ln -sfn /dev/shm/litert-models-mgptqr2f32 ~/.litert-lm/models/mgptqr2f32
bash scripts/lt_eval.sh mgptqr2-litert "mgptqr2f32,gpu,8192" > logs/lt_eval_mgptqr2.log 2>&1
echo "MOBILE R2 DONE $(date)"
