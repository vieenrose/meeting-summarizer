#!/usr/bin/env bash
# 2026-11-05 training meetings, resumable: bash scripts/synth_train.sh <n_muse> <n_glm> (stages 200 -> 500 -> 1000 -> 2000 at 60/40).
# section-min per generator from the dev (asked 120 min on average, got Muse 109, GLM 86). Synthetic content only: Muse trains on requests.
cd /home/luigi/meeting-summarizer
run() { python3 scripts/synth_meeting.py --url go --model $1 --out data/synth_train/$1 --n $2 --seed $3 --parallel 16 --minutes 60 90 120 150 180 --section-min $4 --facts-per "1 至 3" --mix-weights 45 45 10; }
run muse-spark-1.3-contributor $1 10 5.5 >> logs/synth_train_muse.out 2>&1 &
run glm-5.3-flash $2 20 4.3 >> logs/synth_train_glm.out 2>&1 &
wait
echo "TRAIN DONE $1 $2" >> logs/synth_train.out
