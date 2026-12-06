#!/usr/bin/env bash
# 2026-11-13 dev generation check of the A/B adapters (ali20 + msdev, seeds 1-2, d3), baseline d3 scores, then the full-pair run.
cd ~/meeting-summarizer
A=""; for d in ali20 msdev; do for s in 1 2; do A="$A data/qa_s40_cal/$d runs/student/bolt4gb-$d-s$s reports/dev_d3/bolt4gb-$d-s$s.json"; done; done
CUDA_VISIBLE_DEVICES=0 ~/.venvs/d3/bin/python eval/qa_score_d3.py $A >> reports/bolt_dpo_eval.txt 2>&1
scripts/bolt_dpo_eval.sh abdet /home/luigi/models/bolt-dpo/ab_det/step21 "ali20 msdev" "1 2"
scripts/bolt_dpo_eval.sh abexact /home/luigi/models/bolt-dpo/ab_exact/step21 "ali20 msdev" "1 2"
