#!/usr/bin/env bash
# The missing baseline: v5 (not trained for titles) titling the 38 IVOD journals, as v6 did.
set -uo pipefail
cd /home/luigi/meeting-summarizer
until grep -qE "V7 DONE|failed" reports/v7_iteration.txt 2>/dev/null; do sleep 60; done
~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.72 \
  --max-num-seqs 8 --port 8700 > logs/judge_t5.log 2>&1 &
JU=$!
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
CUDA_VISIBLE_DEVICES=1 ~/llama.cpp/build-cuda/bin/llama-server -m $PWD/runs/sft/agent/ft-v5-q4_0.gguf -ngl 99 -c 65536 -np 4 \
  --jinja --port 8140 --alias rt > logs/title_v5b.srv.log 2>&1 &
ST=$!
until curl -sf localhost:8140/health >/dev/null; do sleep 3; done
python3 eval/title_eval.py --run runs/student/h38-ft-v5 --split data/split_rt_heldout38.json --gold runs/v2/w4000 \
  --titler http://127.0.0.1:8140/v1:rt --judge http://127.0.0.1:8700/v1:judge --tag h38/v5 --out reports/titles_h38_v5.json 2>&1 | tail -1 | tee -a reports/title_eval.txt
kill $ST $JU
