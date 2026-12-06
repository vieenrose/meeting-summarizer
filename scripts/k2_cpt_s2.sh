#!/bin/bash
# Stage 2 of scripts/k2_cpt.sh alone. micro 1 x accum 64: micro 2 OOMs at full FT (69k-vocab fp32 logits).
cd ~/meeting-summarizer
D=~/data_cpt/bin_ext
R=reports/k2_cpt.txt; echo "start $(date)" | tee -a $R
export PYTORCH_ALLOC_CONF=expandable_segments:True
python3 -m torch.distributed.run --nproc_per_node 2 --master_port 29581 distill/cpt_train.py \
  --base runs/cpt/k2-s1/final --data $D --out runs/cpt/k2-s2 --train all --lr 5e-5 --epochs 1 \
  --micro 1 --accum 64 --save-every 200 > logs/cpt_k2_s2.log 2>&1 || { echo "stage 2 failed" | tee -a $R; exit 1; }
grep -E "val" logs/cpt_k2_s2.log | sed 's/^/s2 /' | tee -a $R
echo "CPT DONE $(date)" | tee -a $R
