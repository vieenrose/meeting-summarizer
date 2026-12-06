#!/usr/bin/env bash
# 2026-11-16 #81: g0mob (GPTQ calibrated on the E2B agent rows, 4k) loses the quality of the candidate on dev+ (contradicted 23-36 % vs 9-25 %).
# Same GPTQ with a task calibration: Bolt RD prompts (head + tail of the transcript) + chosen summaries of the training pool
# (data/gptq_calib_bolt.jsonl, from bolt_pairs_covsup + bolt_pairs_s18; no dev+ or test meeting). Output /home/luigi/models/v5g0m/mobile4c.
set -uo pipefail
cd /home/luigi/meeting-summarizer; PY=~/.venvs/vllm/bin/python; export CUDA_VISIBLE_DEVICES=0; H=/home/luigi/models/v5g0m; R=reports/v5_g0m_mobile.txt
$PY distill/gptq_mobile.py --base $H/pre --dense $H/hfs --rows data/gptq_calib_bolt.jsonl --calib 96 --max-len 8192 --damp 0.001 --group 6 --out $H/mobile4c > logs/g0m_gptq_c.log 2>&1 || { echo "g0m gptq c failed" >> $R; exit 1; }
echo "task calibration:" >> $R; grep -E "val loss|wrote" logs/g0m_gptq_c.log | cut -c1-200 >> $R; echo "G0M MOBILE C DONE $(date +%H:%M)" >> $R
