#!/usr/bin/env bash
# 2026-11-11 user: use both GPUs each hour. Seed scoring worker (q38 thinking judge): pool_seedq.sh PORT ORDER; jobs are claimed with a lock dir so two workers (GPU0 8792, GPU1 8791) share the list.
cd ~/meeting-summarizer; P=$1; R=reports/pool_cal40q.txt; export QA_THINK=1; unset QA_EFFORT QA_KEY_FILE; mkdir -p reports/pool_cal40q/lock
J=$(for D in moneyshow ivod alimeeting aishell4; do for s in 1 2 3 4 5 6 7 8; do echo pool-rdsft1p1t9s$s-$D; done; done); [ "$2" = rev ] && J=$(echo "$J" | tac)
if [ "$2" = rev ]; then   # first: AISHELL-4 sessions still empty after the catch-up (judge replies unparsed) → rescore q38 A/B on them, calibrate
  Q=data/qa_s40_fixq2/aishell4; mkdir -p $Q; for f in data/qa_s40_fixq/aishell4/*.json; do b=$(basename $f); [ -f data/qa_s40_cal/aishell4/$b ] || ln -sf $(readlink -f $f) $Q/$b; done
  for X in A B; do python3 eval/qa_score_mcq.py $Q runs/student/q38rd$X-pool-aishell4 reports/pool_cal40q/fix2-q38rd$X-pool-aishell4.json --url http://127.0.0.1:$P/v1 --model q38 --parallel 6 2>&1 | tail -n 1 | cut -c1-250 >> $R; done
  python3 eval/qa_cal.py $Q reports/pool_cal40q/fix2-q38rdA-pool-aishell4.json reports/pool_cal40q/fix2-q38rdB-pool-aishell4.json data/qa_s40_cal/aishell4 >> $R 2>&1; fi
for C in $J; do D=${C##*-}; [ -f reports/pool_cal40q/$C.json ] && continue; mkdir reports/pool_cal40q/lock/$C 2>/dev/null || continue
  python3 eval/qa_score_mcq.py data/qa_s40_cal/$D runs/student/$C reports/pool_cal40q/$C.json --url http://127.0.0.1:$P/v1 --model q38 --parallel 6 2>&1 | tail -n 1 | cut -c1-250 >> $R; done
echo "SEEDQ $P DONE $(date +%H:%M)" >> $R
