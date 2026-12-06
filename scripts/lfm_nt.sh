#!/usr/bin/env bash
# LFM2.5-2.6B rerun with the lfm-nothink template (the "auto" template masked the reply's first tokens).
set -uo pipefail
cd /home/luigi/meeting-summarizer
o=runs/sft/lfm25-2.6b-nt; R=reports/screen_2b.txt; PY=~/.venvs/vllm/bin/python
kill $(cat logs/judge_dev.pid) $(cat logs/dev_student.pid) 2>/dev/null
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 2000 ]; do sleep 5; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -m torch.distributed.run --nproc_per_node 2 distill/sft_agent.py \
  --base LiquidAI/LFM2.5-2.6B --targets '.*model\.layers\.\d+\.(self_attn\.(q|k|v|out)_proj|conv\.(in|out)_proj|feed_forward\.w[123])' \
  --template lfm-nothink --rank 32 --lr 2e-4 --epochs 2 --accum 4 --rows data/train/agent_sft_rows_v8strict.jsonl \
  --out $o/lora > logs/sft_lfm25-nt.log 2>&1 || { echo "LFM NT FAILED" >> $R; exit 1; }
grep "val loss" logs/sft_lfm25-nt.log >> $R
e=$(python3 -c "import re;v=[float(x) for x in re.findall(r'epoch \d val loss ([\d.]+)',open('logs/sft_lfm25-nt.log').read())];print(v.index(min(v)))")
echo "merge epoch$e" >> $R
CUDA_VISIBLE_DEVICES=0 $PY distill/merge_agent_lora.py --base LiquidAI/LFM2.5-2.6B --adapter $o/lora/epoch$e --out $o/ft-q4_0.gguf \
  > logs/merge_lfm25-nt.log 2>&1 || { echo "LFM NT FAILED merge" >> $R; exit 1; }
env SERVER_ARGS="--skip-chat-parsing --chat-template-file $PWD/runs/sft/lfm25-2.6b/nothink.jinja" STUDENT_CTX=16384 \
  MODEL=$PWD/$o/ft-q4_0.gguf PREFIX=q12 SPLIT=data/split_rt_quick12.json bash scripts/rt_dev.sh lfm25-2.6b-nt \
  --harness v5 --no-check --overview none --number-section --read-max-tokens 400 --window-tokens 1500 \
  --restart-journal-tokens 1200 --ctx 4096 >> $R 2>&1
echo "LFM NT DONE" >> $R
