#!/bin/bash
# 2026-11-10 user: stop rdb2 at 4 passes (s0..s3). When the 16 verdict files exist, stop scripts/spark_rd_b.sh (PID $1, children by parent PID),
# free the sampler on 8793 (PID $2) and write the "rdb2 DONE" line that scripts/spark_rd_sft2.sh waits for.
cd ~/meeting-summarizer; R=reports/spark_rdb.txt
until [ $(for k in 0 1 2 3; do for D in moneyshow ivod alimeeting aishell4; do [ -s reports/spark/rdb2-$D-s$k-flat.json ] && echo x; done; done | wc -l) -eq 16 ]; do sleep 20; done
C=$(pgrep -P $1); kill $1 $C 2>/dev/null; for c in $C; do pkill -P $c 2>/dev/null; done; sleep 2; kill $2 2>/dev/null
echo "$(date +%m-%d\ %H:%M) rdb2 stopped at 4 passes (user); s7 partial samples unjudged, unused" >> $R; echo "$(date +%m-%d\ %H:%M) rdb2 DONE" >> $R
