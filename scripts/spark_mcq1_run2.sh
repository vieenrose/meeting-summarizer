#!/usr/bin/env bash
# 2026-11-11 replaces the tail of spark_mcq1_run.sh: training needs GPU0 only, so it must not wait for the control scoring on GPU1 (GPU0 was idle).
# Waits until the old driver (PID $1) has built the three row files after the 8 ivodL verdicts, kills it by PID, then runs the arms.
cd ~/meeting-summarizer; R=reports/spark_mcq1.txt
until [ $(ls reports/spark/ | grep -c ivodL-flat.json) -ge 8 ] && [ data/spark_mcq1mix_rows.jsonl -nt reports/spark/pool-rdsft1p1t9s8-ivodL-flat.json ]; do sleep 20; done
sleep 5; kill $1 2>/dev/null
bash scripts/spark_mcq1.sh mcq1t data/spark_mcq1top3_rows.jsonl; bash scripts/spark_mcq1.sh mcq1b data/spark_mcq1best_rows.jsonl; bash scripts/spark_mcq1.sh mcq1m data/spark_mcq1mix_rows.jsonl
echo "MCQ1 ALL DONE $(date +%H:%M)" >> $R
