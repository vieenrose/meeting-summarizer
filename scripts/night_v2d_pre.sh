#!/usr/bin/env bash
# Use the idle GPU 1 / CPU while e4bRC still trains: inject+fuse E2B C and RC, GPTQ E4B C on GPU 1.
# night_v2d.sh's export_() then finds the outputs and skips these steps.
set -uo pipefail; cd /home/luigi/meeting-summarizer; R=reports/night_v2.txt; PY=~/.venvs/vllm/bin/python
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
log() { echo "$(date +%H:%M) $*" | tee -a $R; }
inj() { T=$1; U=$2
  PATH=$HOME/.venvs/litertlm/bin:$PATH LITERT_UNPACKED=$U /dev/shm/ltvenv/bin/python distill/inject_litertlm.py --mobile runs/mobile/gptq-$T --activation-type fp32 \
    --no-prefill-1024 --tflite-out runs/mobile/${T}_main.tflite --out runs/mobile/$T.litertlm > logs/inject_$T.log 2>&1 && log "$T injected (pre)" || log "$T inject failed (pre)"; }
( [ -f runs/mobile/e2bC_main.tflite ] || inj e2bC /dev/shm/ltunpack/google; inj e2bRC /dev/shm/ltunpack/google ) &
CUDA_VISIBLE_DEVICES=1 $PY distill/gptq_mobile.py --base /dev/shm/mobile4-tf --lora runs/sft/e4bC/epoch0/qat_lora.safetensors --damp 0.001 --group 6 \
  --out runs/mobile/gptq-e4bC > logs/gptq_e4bC.log 2>&1 && log "e4bC gptq done on GPU1 (pre): $(grep 'GPTQ val loss' logs/gptq_e4bC.log)" || log "e4bC gptq failed (pre)"
wait
