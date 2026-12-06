#!/usr/bin/env bash
# 2026-11-16 #81: the final candidate (bolt-bf16 + psent3n merged, /home/luigi/models/v5g0m/hf) onto Google's E4B mobile grid, same recipe as
# scripts/bolt_mobile_base.sh (hfs = merged weights under the model-0* name + the 54 KV-shared tensors PEFT dropped, taken from bolt-bf16; bolt_to_mobile -> activation calibration -> GPTQ of the linears). Output /home/luigi/models/v5g0m/mobile4 (GPU0).
set -uo pipefail
cd /home/luigi/meeting-summarizer; PY=~/.venvs/vllm/bin/python; export CUDA_VISIBLE_DEVICES=0; H=/home/luigi/models/v5g0m; R=reports/v5_g0m_mobile.txt
[ -d /dev/shm/mobile4-tf ] || cp -r /media/big-disk-2/shm_archive_20261103/mobile4-tf /dev/shm/
$PY distill/bolt_to_mobile.py --bolt $H/hfs --base /dev/shm/mobile4-tf --out $H/pre > logs/g0m_pre.log 2>&1 || { echo "g0m pre failed" >> $R; exit 1; }
tail -2 logs/g0m_pre.log >> $R; $PY distill/bolt_act_calib.py --pre $H/pre --bolt $H/hfs >> logs/g0m_pre.log 2>&1 || { echo "g0m calib failed" >> $R; exit 1; }
$PY distill/gptq_mobile.py --base $H/pre --dense $H/hfs --damp 0.001 --group 6 --out $H/mobile4 > logs/g0m_gptq.log 2>&1 || { echo "g0m gptq failed" >> $R; exit 1; }
grep -E "val loss|wrote" logs/g0m_gptq.log | cut -c1-200 >> $R; echo "G0M MOBILE DONE $(date +%H:%M)" >> $R
