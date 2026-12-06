#!/usr/bin/env bash
cd /home/luigi/meeting-summarizer
U=http://100.81.25.82:30000/v1; M=qwen3.8-flash-next
python3 eval/judge_prose_tx.py --candidate runs/student/ja-bonsai2-off --split data/split_judgecheck.json --think --parallel 4 \
  --judge-url $U --judge-model $M --out reports/judge_prose_tx_spark_think_ja-bonsai2-off.json 2>&1 | tail -1 | tee -a reports/v2_judge_think.txt
echo THINKCHECK DONE | tee -a reports/v2_judge_think.txt
