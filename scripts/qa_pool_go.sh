#!/usr/bin/env bash
# 2026-11-11 user "go 2.": OpenCode Go (deepseek-v4.1-flash, reasoning off) writes pool questionnaires in parallel with the local q38 job
# (qa_pool.sh, forward order); this one walks each set backwards, skips existing files, and stops once the summed Go allowance reaches $BUDGET.
cd ~/meeting-summarizer; R=reports/qa_pool_go.txt; BUDGET=${BUDGET:-1.10}
spent() { cat data/qa_pool/*.usage.jsonl 2>/dev/null | python3 -c "import sys,json; print(f'{sum(json.loads(l).get(\"opencode\",{}).get(\"allowance\",0) for l in sys.stdin):.3f}')"; }
for s in aishell4:data/aishell4/transcripts:39 alimeeting:data/alimeeting/transcripts:46 ivod:data/v2/transcripts:84 moneyshow:data/moneyshow/transcripts:43; do IFS=: read D TR N <<< "$s"
  for L in $(seq 8 8 $((N + 7))); do
    python3 -c "import sys; sys.exit(0 if $(spent) < $BUDGET else 1)" || { echo "BUDGET STOP spent $(spent) $(date -u +%H:%M)" >> $R; exit 0; }
    python3 eval/qa_build.py data/split_rdb_$D.json $TR data/qa_pool/$D --slices 16 --per 7 --url go --model deepseek-v4.1-flash --parallel 8 --reverse --limit $L 2>&1 | tail -n 1 | cut -c1-300 >> $R
    echo "  $D limit $L spent $(spent) $(date -u +%H:%M)" >> $R
  done
done; echo "GO POOL DONE spent $(spent) $(date -u +%H:%M)" >> $R
