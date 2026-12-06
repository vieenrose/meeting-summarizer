#!/usr/bin/env bash
# 2026-11-05 resume synth_train.sh <n_muse> <n_glm> across Go rate limits. Stops when complete, at $3 budget cap (default 30 of allowance), or after 16 rounds without progress.
cd /home/luigi/meeting-summarizer
M=$1; G=$2; CAP=${3:-30}; idle=0; last=-1
count() { echo $(( $(ls data/synth_train/muse-spark-1.3-contributor/gold | wc -l) + $(ls data/synth_train/glm-5.3-flash/gold | wc -l) )); }
spent() { python3 -c "
import json,glob
print(sum((json.loads(l).get('usage') or {}).get('opencode',{}).get('allowance',0) or 0 for f in glob.glob('data/synth_train/*/usage.jsonl') for l in open(f)))"; }
while :; do
  n=$(count); s=$(spent); echo "$(date '+%m-%d %H:%M') meetings $n spent \$$s" >> logs/synth_loop.out
  [ "$n" -ge $((M+G)) ] && { echo "LOOP DONE $n \$$s" >> logs/synth_loop.out; exit 0; }
  python3 -c "import sys;sys.exit(0 if $s<$CAP else 1)" || { echo "LOOP BUDGET STOP $n \$$s" >> logs/synth_loop.out; exit 1; }
  [ "$n" -eq "$last" ] && idle=$((idle+1)) || idle=0; last=$n
  [ $idle -ge 16 ] && { echo "LOOP STALLED $n \$$s" >> logs/synth_loop.out; exit 1; }
  [ $idle -gt 0 ] && sleep 1800
  bash scripts/synth_train.sh $M $G
done
