#!/usr/bin/env bash
cd /home/luigi/meeting-summarizer
U=http://100.81.25.82:30000/v1; M=qwen3.8-flash-next
for d in nj25-ja-off ja-bonsai2-off ja-bonsai2-off-draft; do
  python3 eval/judge_prose_tx.py --candidate runs/student/$d --judge-url $U --judge-model $M \
    --out reports/judge_prose_tx_spark_$d.json 2>&1 | tail -1 | tee -a reports/v2_ja_spark.txt
done
python3 eval/judge_prose.py --candidate runs/student/ja-bonsai2-off --judge-url $U --judge-model $M \
  --out reports/judge_prose_spark_ja-bonsai2-off.json 2>&1 | tail -1 | tee -a reports/v2_ja_spark.txt
# gold calibration with the same judge
python3 eval/judge_prose_tx.py --candidate runs/v2/w4000 --judge-url $U --judge-model $M \
  --out reports/judge_prose_tx_spark_w4000.json 2>&1 | tail -1 | tee -a reports/v2_ja_spark.txt
echo SPARK DONE | tee -a reports/v2_ja_spark.txt
