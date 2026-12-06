#!/usr/bin/env bash
# K2 zh-TW-ization after the vocab extension (runs/base/k2-zhtw-ext), both GPUs data-parallel:
# stage 1 trains only embeddings + lm_head (~50M tokens) so the 5000 new rows align with the body,
# stage 2 is full continued pretraining on the whole mix (~410M tokens: ASR x2, zh-TW wiki, filtered C4, en replay).
set -uo pipefail
cd /home/luigi/meeting-summarizer
until grep -q "K2 DONE\|judge failed" logs/k2_screen3.log; do sleep 30; done
for p in $(pgrep -f '^/home/luigi/.venvs/cu13/bin/python -m vllm'); do kill $p; done
kill $(cat logs/dev_student.pid 2>/dev/null) 2>/dev/null
while nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000{f=1} END{exit !f}'; do sleep 10; done
R=reports/k2_cpt.txt; echo "start $(date)" | tee -a $R
D=~/data_cpt/bin_ext
python3 -m torch.distributed.run --nproc_per_node 2 --master_port 29581 distill/cpt_train.py \
  --base runs/base/k2-zhtw-ext --data $D --out runs/cpt/k2-s1 --train embed --lr 3e-4 --epochs 0.12 \
  --save-every 100000 > logs/cpt_k2_s1.log 2>&1 || { echo "stage 1 failed" | tee -a $R; exit 1; }
grep -E "val" logs/cpt_k2_s1.log | sed 's/^/s1 /' | tee -a $R
python3 -m torch.distributed.run --nproc_per_node 2 --master_port 29581 distill/cpt_train.py \
  --base runs/cpt/k2-s1/final --data $D --out runs/cpt/k2-s2 --train all --lr 5e-5 --epochs 1 \
  --save-every 200 > logs/cpt_k2_s2.log 2>&1 || { echo "stage 2 failed" | tee -a $R; exit 1; }
grep -E "val" logs/cpt_k2_s2.log | sed 's/^/s2 /' | tee -a $R
echo "CPT DONE $(date)" | tee -a $R
