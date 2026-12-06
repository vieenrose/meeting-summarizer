#!/usr/bin/env bash
# 2026-11-03 Gemma-4-31B (:8635, -np 2) one-pass at the 1k target, thinking off
cd /home/luigi/meeting-summarizer
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
G="python3 eval/onepass_summary.py --url http://127.0.0.1:8635/v1 --model gemma --len1k --max-tokens 1600 --parallel 2"
$G --split data/split_msdev.json --transcripts data/moneyshow/transcripts --out runs/student/s5-msdev-g31len1k
$G --split data/split_rt_quick12.json --transcripts data/v2/transcripts --out runs/student/s5-q12-g31len1k
$G --split data/split_ali20.json --transcripts data/alimeeting/transcripts --out runs/student/s5-ali20-g31len1k
echo "G31 1K GEN DONE"
