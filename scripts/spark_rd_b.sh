#!/usr/bin/env bash
# 2026-11-10 Stage B (plans/spark_dpo5.md, after the independent review): on-policy samples of the RD SFT model for a filtered
# SFT round 2 (DPO only if that misses). No trim (trim_summary cuts the "- 無" tail). GPU0 samples, GPU1 judges (q38).
# B1: 3 samples/session on the selection split (data/split_rdsel_*: 28 sessions never trained) -> shape + contradiction.
# B2: 8 samples/session on the pool (data/split_rdb_*), judged per sentence on the flattened text.
# GR=--rd-grammar RD_SENT_CHARS=36 T=rdb2: samples under the shape grammar (rdsft1 alone stops each topic after 1 sentence).
# Usage: spark_rd_b.sh [EPOCH]   (default: epoch with fewer dev cap hits, ties -> 1). Waits for "rdsft1 DONE".
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
W=$HOME/spark-rd; BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/spark_rdb.txt; SRC=${SRC:-rdsft1}; T=${T:-rdb1}; mkdir -p logs/rdb
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
until grep -q "$SRC DONE" reports/spark_rd.txt; do sleep 60; done
cap() { grep "$SRC$1-.* capped" reports/spark_rd.txt | tail -n 3 | awk '{s+=$NF} END {print s+0}'; }
E=${1:-$([ "$(cap 0)" -lt "$(cap 1)" ] && echo 0 || echo 1)}; log "$T from $SRC$E (dev cap hits e0 $(cap 0) e1 $(cap 1))"
until curl -sf localhost:8791/v1/models >/dev/null; do sleep 10; done
curl -sf localhost:8793/v1/models >/dev/null || CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $W/spark-$SRC$E.gguf --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8793 > logs/rdb/srv.log 2>&1 & G=$!
until curl -sf localhost:8793/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { log "spark server died"; exit 1; }; done
SPECS="moneyshow:data/moneyshow/transcripts ivod:data/v2/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts"
run() {  # run PREFIX SPLITSTEM K0 K1
  local J=""
  for k in $(seq $3 $4); do for s in $SPECS; do D=${s%%:*}; TR=${s#*:}; C=$1-$D-s$k; SP=data/$2_$D.json
    [ -s reports/spark/$C-flat.json ] && continue
    python3 eval/onepass_summary.py --url http://127.0.0.1:8793/v1 --model spark --prose-rd $GR --max-tokens 3000 --parallel 4 --temperature 0.7 --seed $((k+11)) --split $SP --transcripts $TR --out runs/student/${C}raw > logs/rdb/$C.out 2>&1
    rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/${C}raw runs/student/$C-flat
    [ -n "$J" ] && wait $J   # one judge job at a time
    { python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/$C-flat.json 2>&1 | tail -n 1 | sed "s/^/$C /" >> $R; } & J=$!
  done; done; [ -n "$J" ] && wait $J
}
run ${T}sel split_rdsel 0 2
for s in $SPECS; do D=${s%%:*}; python3 eval/rd_shape.py ${s#*:} ${T}sel-$D-s0raw ${T}sel-$D-s1raw ${T}sel-$D-s2raw >> $R; done
log "$T SEL_DONE"
run $T split_rdb 0 7
for s in $SPECS; do D=${s%%:*}; python3 eval/rd_shape.py ${s#*:} $T-$D-s0raw >> $R; done
kill $G; wait $G 2>/dev/null
log "$T DONE"
