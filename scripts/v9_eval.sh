#!/usr/bin/env bash
# v9 evaluation only (the GRPO run finished; its merge failed on a full disk).
set -uo pipefail
cd /home/luigi/meeting-summarizer
R=reports/v9_grpo.txt
PY=~/.venvs/vllm/bin/python
DEPLOY="--harness v5 --no-check --overview none --number-section --read-max-tokens 400 --restart-journal-tokens 2500 --ctx 8192"
echo "eval restart $(date)" | tee -a $R
CUDA_VISIBLE_DEVICES=0 $PY distill/merge_agent_lora.py --adapter runs/sft/agent/grpo-v9/step100/policy --out runs/sft/agent/ft-v9-q4_0.gguf \
  > logs/merge_v9.log 2>&1 || { echo "merge failed" | tee -a $R; exit 1; }
M=$PWD/runs/sft/agent/ft-v9-q4_0.gguf
env MODEL=$M TRANSCRIPTS=data/alimeeting/transcripts GOLD=runs/v2/ali-gold SPLIT=data/split_ali20.json PREFIX=ali \
  bash scripts/rt_dev.sh ft-v9 $DEPLOY > logs/eval_ali_v9.log 2>&1
env MODEL=$M PREFIX=h38 SPLIT=data/split_rt_heldout38.json bash scripts/rt_dev.sh ft-v9 $DEPLOY > logs/eval_h38_v9.log 2>&1
kill $(cat logs/dev_student.pid) 2>/dev/null; sleep 10
# conversions and titles of the same journals as v5-v8; the judge (8700) is still up from rt_dev.sh
CUDA_VISIBLE_DEVICES=1 ~/llama.cpp/build-cuda/bin/llama-server -m $M -ngl 99 -c 65536 -np 4 --jinja --port 8140 --alias rt > logs/v9_conv.srv.log 2>&1 &
ST=$!
until curl -sf localhost:8140/health >/dev/null; do sleep 3; done
for n in h38 ali; do
  python3 distill/convert_targets.py --journals runs/student/$n-ft-v5 --urls http://127.0.0.1:8140/v1 --model rt --out runs/convert/$n-v9 > /dev/null 2>&1
  python3 eval/judge_prose_notes.py --dir runs/convert/$n-v9 --judge-url http://127.0.0.1:8700/v1 \
    --out reports/judge_prose_notes_$n-v9.json 2>&1 | tail -1 | tee -a $R
done
python3 eval/title_eval.py --run runs/student/h38-ft-v5 --split data/split_rt_heldout38.json --gold runs/v2/w4000 \
  --titler http://127.0.0.1:8140/v1:rt --judge http://127.0.0.1:8700/v1:judge --tag h38/v9 --out reports/titles_h38_v9.json 2>&1 | tail -1 | tee -a $R
python3 eval/title_eval.py --run runs/student/ali-ft-v5 --split data/split_ali20.json --gold runs/v2/ali-gold \
  --transcripts data/alimeeting/transcripts --titler http://127.0.0.1:8140/v1:rt --judge http://127.0.0.1:8700/v1:judge \
  --tag ali/v9 --out reports/titles_ali_v9.json 2>&1 | tail -1 | tee -a $R
kill $ST; kill $(cat logs/judge_dev.pid) 2>/dev/null
for f in logs/eval_ali_v9.log logs/eval_h38_v9.log; do echo "== $f"; grep -E "^runs/student|^decision|precision" $f; done | tee -a $R
python3 eval/rt_report.py "h38-ft-v*" | tee -a $R
python3 eval/rt_report.py "ali-ft-v*" | tee -a $R
echo "V9 DONE $(date)" | tee -a $R
