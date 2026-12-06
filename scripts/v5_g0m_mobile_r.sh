#!/usr/bin/env bash
# 2026-11-16 #81: mobile grid with re-computed MLP row scales (gptq_mobile.py --requant-mlp-bits 4): val loss 1.9030 vs 2.0192 (Google scales), float 1.7612.
# Exact-integer GGUF + dev+ evaluation (same sets, seeds and judge as g0mob) to see whether the dev+ degradation of g0mob shrinks.
set -uo pipefail
cd /home/luigi/meeting-summarizer; PY=~/.venvs/vllm/bin/python; R=reports/v5_g0m_mobile.txt
until [ -s /dev/shm/g0m_mobile4r/model.safetensors ] && ! pgrep -f gptq_mobile.py > /dev/null; do sleep 20; done
echo "requant MLP 4 bits: $(grep -E 'GPTQ val loss' logs/g0m_gptq_r.log)" >> $R
mkdir -p /dev/shm/g0mrtmp
CUDA_VISIBLE_DEVICES=0 $PY distill/export_mobile.py --base /dev/shm/g0m_mobile4r --ref-config /media/big-disk-2/bolt/bf16 --tmp /dev/shm/g0mrtmp --gguf-out /dev/shm/g0mobr.gguf > logs/export_g0m_mobile_r.log 2>&1 \
  || { echo "g0mobr export failed" >> $R; exit 1; }
rm -rf /dev/shm/g0mrtmp; echo "g0mobr gguf $(ls -la /dev/shm/g0mobr.gguf | cut -c25-60) $(date +%H:%M)" >> $R
scripts/v5_dp_eval.sh g0mobr /dev/shm/g0mobr.gguf "1 2" 8797 0 "dpivod dpali dpa4" > logs/v5_dp_eval_g0mobr.out 2>&1
echo "G0MOBR EVAL DONE $(date +%H:%M)" >> $R
