#!/usr/bin/env bash
# 2026-11-12 MCQ round 2: preference (best vs worst own sample, thirds-balanced utility; distill/build_mcq_pairs.py) instead of imitation (round 1 = -0.09).
# DPO from the control on GPU0 only (GPU1 = q38 judge, never killed); whole text in the loss + full NLL anchor + clamped EOS (dpo3/dpo5 lessons).
# Export and dev eval are those of spark_mcq1.sh (it skips its SFT when lora-TAG/epoch1 exists). Usage: spark_mcq2dpo.sh TAG PAIRS [WAIT_PID]
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub PYTORCH_ALLOC_CONF=expandable_segments:True
T=$1; W=$HOME/spark-rd; R=reports/spark_mcq1.txt
[ -n "$3" ] && while kill -0 $3 2>/dev/null; do sleep 30; done
echo "$(date +%m-%d\ %H:%M) $T DPO start $(wc -l < $2) pairs" >> $R
CUDA_VISIBLE_DEVICES=0 ~/.venvs/lfm3/bin/torchrun --nproc_per_node 1 distill/dpo_masked.py --base $W/merged-rdsft1p1 --rows $2 --out $W/lora-$T --epochs 2 --lr ${LR:-5e-5} --accum 4 --val-sessions 8 --full-nll ${FN:-0.5} --eos-w 0.2 --eos-hinge 0.7 > logs/spark_${T}_dpo.log 2>&1 || { echo "$T DPO failed" >> $R; exit 1; }
grep -iE 'val' logs/spark_${T}_dpo.log | tail -n 4 | cut -c1-200 >> $R
bash scripts/spark_mcq1.sh $T $2
