#!/usr/bin/env bash
# 2026-11-11 position-bias diagnostics on q12 (no training), model M, seeds "$@": l3 = last third alone; fp = forced balanced plan (from the chm arm).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
BIN=~/llama.cpp-lfm3/build-cuda/bin; M=${M:-rdsft1p1}; R=reports/spark_rddiag.txt; SP=data/split_rt_quick12.json; TR=data/v2/transcripts; U=http://127.0.0.1:8797/v1
for p in ${WAITPIDS:-}; do while kill -0 $p 2>/dev/null; do sleep 20; done; done
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m ~/spark-rd/spark-$M.gguf --jinja -ngl 999 -c 180000 --parallel 2 --no-context-shift --reasoning off --port 8797 > logs/cov/srv_diag.log 2>&1 & G=$!
until curl -sf localhost:8797/v1/models >/dev/null; do sleep 3; kill -0 $G || exit 1; done
judge() { C=$1; rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/$C runs/student/$C-flat
  python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/q38_$C.json 2>&1 | tail -n 1 | sed 's/^/q38judge /' >> $R
  python3 eval/judge_prose.py --units --candidate runs/student/$C-flat --split $SP --gold runs/v2/w4000 --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 4 --out reports/coverage/$C.json 2>&1 | tail -n 1 >> $R; }
for k in "$@"; do W=runs/student/_diag-q12-s$k
  python3 eval/rd_diag_prep.py $SP $TR runs/student/${M}chms$k-q12 $W >> $R
  C=${M}l3s$k-q12; echo "== $C last third alone $(date -u +%H:%M)" >> $R
  env RD_SENT_CHARS=36 python3 eval/onepass_summary.py --url $U --model spark --prose-rd --rd-grammar --rd-plan --max-tokens 4000 --seed $k --split $SP --transcripts $W/l3 --out runs/student/$C > logs/cov/$C.out 2>&1; judge $C
  C=${M}fps$k-q12; echo "== $C forced balanced plan $(date -u +%H:%M)" >> $R
  env RD_SENT_CHARS=36 RD_PLAN_DIR=$W/plan python3 eval/onepass_summary.py --url $U --model spark --prose-rd --rd-grammar --rd-plan --max-tokens 4000 --seed $k --split $SP --transcripts $TR --out runs/student/$C > logs/cov/$C.out 2>&1; judge $C
done; kill $G; echo "DIAG DONE $(date -u +%H:%M)" >> $R
