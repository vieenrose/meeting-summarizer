#!/usr/bin/env bash
# 2026-11-03 Nemotron-3.5-Bolt-74B-A9B-24GB (vLLM nightly, GPU1, :8640) as one-pass teacher, same prompt as g31len500.
cd /home/luigi/meeting-summarizer
export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
G="python3 eval/onepass_summary.py --url http://127.0.0.1:8640/v1 --model bolt74 --len500 --think --max-tokens 16000 --parallel 2"
$G --split data/split_msdev.json --transcripts data/moneyshow/transcripts --out runs/student/s5-msdev-bolt74think500
$G --split data/split_rt_quick12.json --transcripts data/v2/transcripts --out runs/student/s5-q12-bolt74think500
$G --split data/split_ali20.json --transcripts data/alimeeting/transcripts --out runs/student/s5-ali20-bolt74think500
echo "BOLT74 THINK GEN DONE"
