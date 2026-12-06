#!/usr/bin/env bash
# 2026-11-05 which OpenCode Go model writes the synthetic meetings: same scenario seeds for each model, each on its own API (GO_MODELS).
cd /home/luigi/meeting-summarizer
run() { s=$(date +%s); timeout 1500 python3 scripts/synth_meeting.py --url go --model $1 --out data/synth_bake/$1 --n 3 --seed 2 --parallel 3 --minutes 60 90 100 2>&1 | tail -6
        echo "$1 elapsed $(( $(date +%s) - s )) s"; }
for m in deepseek-v4.1-flash minimax-m3.1-flash mimo-v2.6-flash glm-5.3-flash qwen3.8-flash; do run $m > logs/synth_bake_$m.out 2>&1 & done
wait
cat logs/synth_bake_*.out
echo BAKE DONE
