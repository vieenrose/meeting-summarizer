#!/usr/bin/env bash
# 2026-11-16 #81: the loss of the mobile grid is mostly ACTIVATION quantization (true float 1.12 -> 1.76 with int8 activations and float weights,
# -> 1.90-2.02 with quantized weights; RD rows: 4.00 -> 4.99 -> 5.24). The activation scales were calibrated on 24 E2B-agent rows (4k).
# Test: recalibrate them on the RD task rows (data/gptq_calib_bolt.jsonl, training pool only), then GPTQ on the same rows. Screen = RD val loss vs 4.99 / 5.24.
set -uo pipefail
cd /home/luigi/meeting-summarizer; PY=~/.venvs/vllm/bin/python; export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; H=/home/luigi/models/v5g0m; R=reports/v5_g0m_mobile.txt
rm -rf /dev/shm/g0m_pre_a; cp -r $H/pre /dev/shm/g0m_pre_a
$PY distill/bolt_act_calib.py --pre /dev/shm/g0m_pre_a --bolt $H/hfs --rows data/gptq_calib_bolt.jsonl --n 48 > logs/g0m_pre_a.log 2>&1 || { echo "g0m act calib a failed" >> $R; exit 1; }
$PY distill/gptq_mobile.py --base /dev/shm/g0m_pre_a --dense $H/hfs --rows data/gptq_calib_bolt.jsonl --calib 96 --max-len 8192 --damp 0.001 --group 6 --out /dev/shm/g0m_mobile4a > logs/g0m_gptq_a.log 2>&1 || { echo "g0m gptq a failed" >> $R; exit 1; }
echo "activations recalibrated on RD rows: $(grep -E 'val loss' logs/g0m_gptq_a.log | tr '\n' ' ' | cut -c1-260)" >> $R; echo "G0M MOBILE A DONE $(date +%H:%M)" >> $R
