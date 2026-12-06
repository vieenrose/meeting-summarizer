#!/usr/bin/env bash
# 2026-11-11 user: deepseek-v4.1-flash only, more parallel calls: the four pool sets at once, 16 sessions each in flight.
cd ~/meeting-summarizer; R=reports/qa_pool_go.txt; P=()
for s in aishell4:data/aishell4/transcripts alimeeting:data/alimeeting/transcripts ivod:data/v2/transcripts moneyshow:data/moneyshow/transcripts; do IFS=: read D TR <<< "$s"
  python3 eval/qa_build.py data/split_rdb_$D.json $TR data/qa_pool/$D --slices 16 --per 7 --url go --model deepseek-v4.1-flash --parallel 16 > logs/cov/qa_pool_go_$D.log 2>&1 & P+=($!)
done; for p in "${P[@]}"; do wait $p; done
for D in aishell4 alimeeting ivod moneyshow; do tail -n 1 logs/cov/qa_pool_go_$D.log | cut -c1-300 >> $R; done
echo "GO POOL DONE $(date -u +%H:%M)" >> $R
