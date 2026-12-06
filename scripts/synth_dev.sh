#!/usr/bin/env bash
# 2026-11-05 target dev set: 40 synthetic meetings of 1-3 h, 60 % Muse Spark 1.3 and 40 % GLM-5.3-Flash (bake-off verdict).
cd /home/luigi/meeting-summarizer
run() { python3 scripts/synth_meeting.py --url go --model $1 --out data/synth_dev/$1 --n $2 --seed $3 --parallel 8 --minutes 60 90 120 150 180 --section-min 6 --facts-per "1 至 3" --mix-weights 45 45 10 2>&1 | tail -30; }
run muse-spark-1.3-contributor 24 4 > logs/synth_dev_muse.out 2>&1 &
run glm-5.3-flash 16 5 > logs/synth_dev_glm.out 2>&1 &
wait
echo DEV DONE
