#!/usr/bin/env bash
# 2026-11-15 q38 (GPU1, :8791) judges finished pool32rw dirs as v5_rwpool_gpu0.sh completes them.
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
while :; do
  D=$(grep -oE 'pool32rw-[a-zA-Z0-9]+-s[0-9]+' reports/v5_rwpool.txt | sed 's#^#runs/v5parts/#')
  [ -n "$D" ] && python3 distill/v5_rwpairs_judge.py $D >> reports/v5_rwpairs.txt 2>> logs/v5dpo/rwpairs.log
  grep -q "RWPOOL DONE" reports/v5_rwpool.txt && { python3 distill/v5_rwpairs_judge.py $D >> reports/v5_rwpairs.txt 2>> logs/v5dpo/rwpairs.log; break; }
  sleep 120
done
echo "RWPAIRS DONE $(date +%H:%M)" >> reports/v5_rwpairs.txt
