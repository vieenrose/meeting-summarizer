#!/usr/bin/env bash
# E4B mobile v1: the E2B-mobile r1 recipe (float LoRA on v6 rows, GPTQ on Google's grid, injection into
# Google's E4B .litertlm with fp32 GPU activations), IVOD 38 + prose + titles on LiteRT-LM.
set -uo pipefail
cd /home/luigi/meeting-summarizer
PY=~/.venvs/vllm/bin/python
# wait for the KD judging (reading eval, then prose/titles) to finish, then free the GPUs
until grep -q "PT DONE" logs/lt_pt_mgptqkd11.log 2>/dev/null; do sleep 60; done
pkill -f "vllm.entrypoints.openai.api_server --model bahadirakdemir" ; sleep 60
CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29541 distill/sft_mobile_qat.py --base /dev/shm/mobile4-tf \
  --rows data/train/agent_sft_rows_v6.jsonl --epochs 1 --weight-fq off --out runs/sft/mobile4/lora-v1s1 > logs/sft_mobile4_v1s1.log 2>&1 || { echo "E4B training failed"; exit 1; }
grep "val loss" logs/sft_mobile4_v1s1.log
CUDA_VISIBLE_DEVICES=0 $PY distill/gptq_mobile.py --base /dev/shm/mobile4-tf --lora runs/sft/mobile4/lora-v1s1/epoch0/qat_lora.safetensors --damp 0.001 \
  --group 6 --out /dev/shm/mobile4-gptq-v1 > logs/gptq_mobile4_v1.log 2>&1 || { echo "E4B GPTQ failed"; exit 1; }
grep "val loss" logs/gptq_mobile4_v1.log
LITERT_UNPACKED=/dev/shm/ltunpack/google4 /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile /dev/shm/mobile4-gptq-v1 \
  --activation-type fp32 --out /dev/shm/m4gptqf32.litertlm 2>&1 | tail -2
mkdir -p /dev/shm/litert-models-m4gptqf32; ln -sf /dev/shm/m4gptqf32.litertlm /dev/shm/litert-models-m4gptqf32/model.litertlm
ln -sfn /dev/shm/litert-models-m4gptqf32 ~/.litert-lm/models/m4gptqf32
bash scripts/lt_eval.sh m4gptq-litert "m4gptqf32,gpu,8192" > logs/lt_eval_m4gptq.log 2>&1
bash scripts/lt_prose_titles.sh m4gptq "m4gptqf32,gpu,8192" > logs/lt_pt_m4gptq.log 2>&1
echo "MOBILE4 V1 DONE $(date)"
