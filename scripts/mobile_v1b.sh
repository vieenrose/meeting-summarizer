#!/usr/bin/env bash
# Mobile v1, stage 1 (LoRA delta kept in float): its quality before any deployment quantization.
# base mobile weights + delta -> HF float -> GGUF Q8_0 (near lossless) -> IVOD 38: reading, prose, titles.
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/mobile_v1.txt
PY=~/.venvs/vllm/bin/python
echo "v1b start $(date)" | tee -a $R
CUDA_VISIBLE_DEVICES= $PY distill/export_mobile.py --base /dev/shm/mobile-tf --lora runs/sft/mobile/lora-v1s1/epoch0/qat_lora.safetensors \
  --float-merge --hf-out /dev/shm/mobile-v1s1-hf > logs/export_mobile_v1s1.log 2>&1 || { echo "export failed" | tee -a $R; exit 1; }
$PY ~/llama.cpp/convert_hf_to_gguf.py /dev/shm/mobile-v1s1-hf --outtype f16 --outfile /dev/shm/mobile-v1s1-f16.gguf > logs/conv_mobile_v1s1.log 2>&1 \
  && ~/llama.cpp/build-cuda/bin/llama-quantize /dev/shm/mobile-v1s1-f16.gguf runs/sft/mobile/mobile-v1s1-q8_0.gguf Q8_0 > /dev/null 2>&1 \
  || { echo "gguf failed" | tee -a $R; exit 1; }
rm -f /dev/shm/mobile-v1s1-f16.gguf
M=$PWD/runs/sft/mobile/mobile-v1s1-q8_0.gguf
ls -la $M | tee -a $R
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --restart-journal-tokens 2500 --ctx 8192"
env MODEL=$M PREFIX=h38 SPLIT=data/split_rt_heldout38.json bash scripts/rt_dev.sh mobile-v1s1 $DEPLOY > logs/eval_h38_mobile-v1s1.log 2>&1
kill $(cat logs/dev_student.pid) 2>/dev/null; sleep 10
CUDA_VISIBLE_DEVICES=1 ~/llama.cpp/build-cuda/bin/llama-server -m $M -ngl 99 -c 65536 -np 4 --jinja --port 8140 --alias rt > logs/mobile-v1s1_conv.srv.log 2>&1 &
ST=$!
until curl -sf localhost:8140/health >/dev/null; do sleep 3; done
python3 distill/convert_targets.py --journals runs/student/h38-ft-v5 --urls http://127.0.0.1:8140/v1 --model rt --out runs/convert/h38-mobile-v1s1 > /dev/null 2>&1
python3 eval/judge_prose_notes.py --dir runs/convert/h38-mobile-v1s1 --judge-url http://127.0.0.1:8700/v1 --out reports/judge_prose_notes_h38-mobile-v1s1.json 2>&1 | tail -1 | tee -a $R
python3 eval/title_eval.py --run runs/student/h38-ft-v5 --split data/split_rt_heldout38.json --gold runs/v2/w4000 \
  --titler http://127.0.0.1:8140/v1:rt --judge http://127.0.0.1:8700/v1:judge --tag h38/mobile-v1s1 --out reports/titles_h38_mobile-v1s1.json 2>&1 | tail -1 | tee -a $R
kill $ST; kill $(cat logs/judge_dev.pid) 2>/dev/null
grep -E "^runs/student|^decision|precision" logs/eval_h38_mobile-v1s1.log | tee -a $R
python3 eval/rt_report.py "h38-*" | grep -E "^run|mobile|ft-v6 |ft-v8 |ft-v11 " | tee -a $R
echo "MOBILE V1B DONE $(date)" | tee -a $R
