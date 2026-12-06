#!/bin/bash
# 2026-11-10 user: stop rdb2 at 4 passes; then stop q38 (user approved 08:40 UTC) so that rdsft2 trains on both GPUs.
# $1 = spark_rd_b.sh PID, $2 = sampler 8793 PID. Rows for rdsft2 and rdsft2p are built here: spark_rd_sft2*.sh would call q38 before building.
cd ~/meeting-summarizer; R=reports/spark_rdb.txt; log() { echo "$(date +%m-%d\ %H:%M) $*" >> $R; }
until [ $(for k in 0 1 2 3; do for D in moneyshow ivod alimeeting aishell4; do [ -s reports/spark/rdb2-$D-s$k-flat.json ] && echo x; done; done | wc -l) -eq 16 ]; do sleep 20; done
C=$(pgrep -P $1); kill $1 $C 2>/dev/null; for c in $C; do pkill -P $c 2>/dev/null; done; sleep 2; kill $2 2>/dev/null
H=$(pgrep -f "spark_rd_b_gpu[1].sh"); [ -n "$H" ] && { C=$(pgrep -P $H); kill $H $C 2>/dev/null; }
log "rdb2 stopped at 4 passes (user)"
for s in moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts; do D=${s%%:*}; for k in 0 1 2 3; do C=rdb2-$D-s$k
  python3 distill/rd_filter.py runs/student/${C}raw reports/spark/$C-flat.json runs/student/$C-clean --max-drop 0.3 --transcripts ${s#*:} > logs/rdb/filter-$C.out 2>&1
done; done
python3 distill/build_rd_rows2.py --prefix rdb2 --out data/spark_rdsft2_rows.jsonl >> $R 2>&1 || { log "rows failed"; exit 1; }
python3 distill/build_rd_rows2.py --plan --prefix rdb2 --out data/spark_rdsft2p_rows.jsonl >> $R 2>&1 || { log "rows failed"; exit 1; }
while kill -0 2968535 2>/dev/null; do sleep 30; done   # rdsft1p eval still needs the judge
Q=$(pgrep -f "ninfer-serve .*--port 879[1]"); [ -n "$Q" ] && kill $Q; log "q38 stopped ($Q) for 2-GPU training"
until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1) -lt 6000 ]; do sleep 5; done
log "rdb2 DONE"
