#!/usr/bin/env bash
# E4B mobile v1: injection (litert-lm path fixed), then IVOD 38 + prose + titles.
set -uo pipefail
cd /home/luigi/meeting-summarizer
LITERT_UNPACKED=/dev/shm/ltunpack/google4 /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile /dev/shm/mobile4-gptq-v1 \
  --activation-type fp32 --litert-lm /home/luigi/.venvs/litertlm/bin/litert-lm --out /dev/shm/m4gptqf32.litertlm 2>&1 | tail -2
[ -f /dev/shm/m4gptqf32.litertlm ] || { echo "inject failed"; exit 1; }
mkdir -p /dev/shm/litert-models-m4gptqf32; ln -sf /dev/shm/m4gptqf32.litertlm /dev/shm/litert-models-m4gptqf32/model.litertlm
ln -sfn /dev/shm/litert-models-m4gptqf32 ~/.litert-lm/models/m4gptqf32
python3 /home/luigi/.claude/jobs/6312b033/tmp/ask.py "m4gptqf32,gpu,8192" 2>&1 | tail -1
bash scripts/lt_eval.sh m4gptq-litert "m4gptqf32,gpu,8192" > logs/lt_eval_m4gptq.log 2>&1
bash scripts/lt_prose_titles.sh m4gptq "m4gptqf32,gpu,8192" > logs/lt_pt_m4gptq.log 2>&1
echo "MOBILE4 V1 DONE $(date)"
