#!/usr/bin/env bash
# 2026-11-05 length test for the chosen generators: ~2 h meetings with a lower fact density and less English.
cd /home/luigi/meeting-summarizer
run() { s=$(date +%s); timeout 2400 python3 scripts/synth_meeting.py --url go --model $1 --out data/synth_2htest/$1 --n 4 --seed 3 --parallel 4 --minutes 90 120 150 --section-min 4.5 --facts-per "1 至 3" --mix-weights 45 45 10 2>&1 | tail -6
        echo "$1 elapsed $(( $(date +%s) - s )) s"; }
for m in muse-spark-1.3-contributor glm-5.3-flash; do run $m > logs/synth_2htest_$m.out 2>&1 & done
wait
echo TEST DONE
