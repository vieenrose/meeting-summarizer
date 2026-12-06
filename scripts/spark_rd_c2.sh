#!/usr/bin/env bash
# 2026-11-10 Stage C retry: the rdb2 pool (rdsft10 samples, old length rule) gave 15 ivod rows. Resample the pool with the best model
# (rdsft1p1 + plan + grammar, unified length rule), 4 samples/session, judge, then spark_rd_c.sh (correct -> rows -> gate -> SFT).
cd ~/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub RD_SENT_CHARS=36
W=$HOME/spark-rd; BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/spark_rdc.txt; T=rdb3
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $W/spark-rdsft1p1.gguf --jinja -ngl 999 -c 262144 --parallel 4 --no-context-shift --reasoning off --port 8793 > logs/rdc/srv.log 2>&1 & G=$!
until curl -sf localhost:8793/v1/models >/dev/null; do sleep 3; kill -0 $G 2>/dev/null || { log "spark server died"; exit 1; }; done
J=""
for k in 0 1 2 3; do for s in ivod:data/v2/transcripts moneyshow:data/moneyshow/transcripts alimeeting:data/alimeeting/transcripts aishell4:data/aishell4/transcripts; do D=${s%%:*}; TR=${s#*:}; C=$T-$D-s$k; SP=data/split_rdb_$D.json
  [ -s reports/spark/$C-flat.json ] && continue
  python3 eval/onepass_summary.py --url http://127.0.0.1:8793/v1 --model spark --prose-rd --rd-plan --rd-grammar --max-tokens 3000 --parallel 4 --temperature 0.7 --seed $((k+11)) --split $SP --transcripts $TR --out runs/student/${C}raw > logs/rdc/$C.out 2>&1
  rm -rf runs/student/$C-flat; python3 eval/flatten_sections.py runs/student/${C}raw runs/student/$C-flat
  [ -n "$J" ] && wait $J
  { python3 eval/judge_prose_tx.py --candidate runs/student/$C-flat --judge-url http://127.0.0.1:8791/v1 --judge-model q38 --parallel 8 --retrieve-uncited --split $SP --transcripts $TR --out reports/spark/$C-flat.json 2>&1 | tail -n 1 | sed "s/^/$C /" >> $R; } & J=$!
done; done; [ -n "$J" ] && wait $J
kill $G; wait $G 2>/dev/null; log "$T sampled"
S=$T T=rdsft3p LENENV=X=1 bash scripts/spark_rd_c.sh
