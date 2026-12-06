#!/usr/bin/env bash
# 2026-11-05 same comparison as synth_bake.sh for 5 more OpenCode Go models the user added.
cd /home/luigi/meeting-summarizer
run() { s=$(date +%s); timeout 1500 python3 scripts/synth_meeting.py --url go --model $1 --out data/synth_bake/$1 --n 3 --seed 2 --parallel 3 --minutes 60 90 100 2>&1 | tail -6
        echo "$1 elapsed $(( $(date +%s) - s )) s"; }
for m in beam-free iceman-contributor-free gpt-6-luna muse-spark-1.3-contributor hy3; do run $m > logs/synth_bake_$m.out 2>&1 & done
wait
echo BAKE MORE DONE
