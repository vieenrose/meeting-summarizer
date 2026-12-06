#!/usr/bin/env bash
# 2026-11-11 MCQ round 1 driver. (1) q38 contradiction verdicts for the 8 long IVOD pool sessions (they had none → were silently ineligible), GPU1 q38;
# (2) rows: best (top-1), top3 (review: more rows, margin = one question), mix (best + q38); (3) arms trained and evaluated one after the other on GPU0.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36 RD_LEN_A=800 RD_LEN_B=500; R=reports/spark_mcq1.txt
for s in 1 2 3 4 5 6 7 8; do C=pool-rdsft1p1t9s$s-ivodL; [ -s reports/spark/$C-flat.json ] && continue
  rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat > /dev/null 2>&1
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 6 --retrieve-uncited --split data/split_rdb_ivodL.json --transcripts data/v2/transcripts --out reports/spark/$C-flat.json 2>&1 | tail -n 1 | cut -c1-200 >> $R; done
for A in best top3 mix; do python3 distill/build_mcq_rows.py --arm $A --out data/spark_mcq1${A}_rows.jsonl 2>&1 | tail -n 1 >> $R; done
while kill -0 4139042 2>/dev/null; do sleep 30; done
bash scripts/spark_mcq1.sh mcq1t data/spark_mcq1top3_rows.jsonl; bash scripts/spark_mcq1.sh mcq1b data/spark_mcq1best_rows.jsonl; bash scripts/spark_mcq1.sh mcq1m data/spark_mcq1mix_rows.jsonl
echo "MCQ1 ALL DONE $(date +%H:%M)" >> $R
