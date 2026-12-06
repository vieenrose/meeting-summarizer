#!/usr/bin/env bash
# Granite-4.0-350M, after two fixes: the merge keeps the base config (layer_types), and llama-server
# skips its tool-call output parser (it rejected the base model's free text with HTTP 500).
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/small_students.txt
PY=~/.venvs/vllm/bin/python
out=runs/sft/g350
kill $(cat logs/judge_dev.pid) 2>/dev/null
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 2000 ]; do sleep 5; done
CUDA_VISIBLE_DEVICES=0 $PY distill/merge_agent_lora.py --base ibm-granite/granite-4.0-350m --adapter $out/lora/epoch1 --out $out/ft-q4_0.gguf \
  > logs/merge_g350.log 2>&1 || { echo "g350 merge failed" | tee -a $R; exit 1; }
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --restart-journal-tokens 2500 --ctx 16384"
for v in base ft; do
  rm -rf runs/student/h38-g350-$v runs/student/nj25-h38-g350-$v
  env SERVER_ARGS=--skip-chat-parsing MODEL=$PWD/$out/$v-q4_0.gguf PREFIX=h38 SPLIT=data/split_rt_heldout38.json \
    bash scripts/rt_dev.sh g350-$v $DEPLOY > logs/eval_h38_g350-$v.log 2>&1
done
kill $(cat logs/dev_student.pid) 2>/dev/null; sleep 10
CUDA_VISIBLE_DEVICES=1 ~/llama.cpp/build-cuda/bin/llama-server -m $PWD/$out/ft-q4_0.gguf -ngl 99 -c 65536 -np 4 --jinja --skip-chat-parsing \
  --port 8140 --alias rt > logs/g350_conv.srv.log 2>&1 &
ST=$!
until curl -sf localhost:8140/health >/dev/null; do sleep 3; done
python3 distill/convert_targets.py --journals runs/student/h38-ft-v5 --urls http://127.0.0.1:8140/v1 --model rt --out runs/convert/h38-g350 > /dev/null 2>&1
python3 eval/judge_prose_notes.py --dir runs/convert/h38-g350 --judge-url http://127.0.0.1:8700/v1 \
  --out reports/judge_prose_notes_h38-g350.json 2>&1 | tail -1 | tee -a $R
python3 eval/title_eval.py --run runs/student/h38-ft-v5 --split data/split_rt_heldout38.json --gold runs/v2/w4000 \
  --titler http://127.0.0.1:8140/v1:rt --judge http://127.0.0.1:8700/v1:judge --tag h38/g350 --out reports/titles_h38_g350.json 2>&1 | tail -1 | tee -a $R
kill $ST; kill $(cat logs/judge_dev.pid) 2>/dev/null
for v in base ft; do echo "== g350-$v"; grep -E "^runs/student|^decision|precision" logs/eval_h38_g350-$v.log; done | tee -a $R
python3 eval/rt_report.py "h38-*" | grep -E "^run|m1|g350|ft-v8" | tee -a $R
echo "G350 DONE $(date)" | tee -a $R
