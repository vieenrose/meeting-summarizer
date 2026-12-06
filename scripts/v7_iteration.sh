#!/usr/bin/env bash
# Iteration v7, same student: teacher v5 traces with DECISION/ACTION types checked by the judge
# (distill/relabel_types.py), the v7 prompt (exclusions: minutes read out, rules, status), plus the
# v6 conversion rows (title, prose). Both GPUs throughout. Evaluate on IVOD 38 and AliMeeting 20
# with section precision, against v5 and v6.
set -uo pipefail
cd /home/luigi/meeting-summarizer
until grep -qE "V6 DONE|failed" reports/v6_iteration.txt 2>/dev/null; do sleep 60; done
R=reports/v7_iteration.txt
PY=~/.venvs/vllm/bin/python
DEPLOY7="--harness v7 --no-check --overview none --number-section --read-max-tokens 400 --restart-journal-tokens 2500 --ctx 8192"
echo "start $(date)" | tee -a $R
~/.venvs/cu13/bin/python -m vllm.entrypoints.openai.api_server --model bahadirakdemir/gemma-4-31B-it-text-fp8 \
  --served-model-name judge --tensor-parallel-size 2 --max-model-len 24000 --gpu-memory-utilization 0.85 \
  --max-num-seqs 16 --port 8700 > logs/judge_v7.log 2>&1 &
JU=$!
until curl -sf localhost:8700/v1/models >/dev/null; do sleep 15; done
python3 distill/relabel_types.py 2>&1 | tail -1 | tee -a $R
kill $JU; sleep 20
$PY distill/build_agent_sft.py --teacher runs/teacher/rt-q38-v7 --system v7 \
  --judged reports/judge_prose_tx_notes-rt-q38-v5-ivod.json,reports/judge_prose_tx_notes-rt-q38-v5-ali.json \
  --out data/train/agent_sft_rows_v7.jsonl 2>&1 | grep -v -i warn | tail -1 | tee -a $R
cat data/train/agent_sft_rows_v7.jsonl $( [ -f data/train/convert_rows.jsonl ] && echo data/train/convert_rows.jsonl ) > data/train/agent_sft_rows_v7all.jsonl
CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node 2 distill/sft_agent.py \
  --rows data/train/agent_sft_rows_v7all.jsonl --epochs 1 --out runs/sft/agent/lora-v7 > logs/sft_v7.log 2>&1 \
  || { echo "sft failed" | tee -a $R; exit 1; }
grep -E "val loss|train segments" logs/sft_v7.log | tee -a $R
CUDA_VISIBLE_DEVICES=0 $PY distill/merge_agent_lora.py --adapter runs/sft/agent/lora-v7/epoch0 --out runs/sft/agent/ft-v7-q4_0.gguf \
  > logs/merge_v7.log 2>&1 || { echo "merge failed" | tee -a $R; exit 1; }
M=$PWD/runs/sft/agent/ft-v7-q4_0.gguf
env MODEL=$M TRANSCRIPTS=data/alimeeting/transcripts GOLD=runs/v2/ali-gold SPLIT=data/split_ali20.json PREFIX=ali \
  bash scripts/rt_dev.sh ft-v7 $DEPLOY7 > logs/eval_ali_v7.log 2>&1
env MODEL=$M PREFIX=h38 SPLIT=data/split_rt_heldout38.json bash scripts/rt_dev.sh ft-v7 $DEPLOY7 > logs/eval_h38_v7.log 2>&1
for f in logs/eval_ali_v7.log logs/eval_h38_v7.log; do echo "== $f"; grep -E "^runs/student|^decision|precision" $f; done | tee -a $R
python3 eval/rt_report.py "h38-ft-v*" | tee -a $R
python3 eval/rt_report.py "ali-ft-v*" | tee -a $R
kill $(cat logs/judge_dev.pid) $(cat logs/dev_student.pid) 2>/dev/null
echo "V7 DONE $(date)" | tee -a $R
