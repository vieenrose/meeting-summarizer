#!/usr/bin/env bash
# 2026-11-06 Spark-X2.6 1.7B and 4B Q4_K_M zero-shot 500F, no thinking, seed 1, on MS-dev 10 + q12 + ali20, Haiku judge; same bench as dory_loops.sh. GPU0, alongside it. Usage: spark_full.sh <pid to wait for, or 0>.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
D=/media/big-disk-2/spark; BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/spark_full.txt; O=reports/spark; mkdir -p $O
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
log start
SPL=("msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts")
arm() { # size port
  CUDA_VISIBLE_DEVICES=0 $BIN/llama-server -m $D/Spark-X2.6-$1-Q4_K_M.gguf --jinja -ngl 999 -c 98304 --no-context-shift --reasoning off --port $2 > logs/sparkf_$1.log 2>&1 & local SV=$!
  until curl -sf localhost:$2/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "$1 server died"; return 1; }; done
  for S in "${SPL[@]}"; do read P SP TR <<< "$S"; local t0=$SECONDS
    python3 eval/onepass_summary.py --url http://127.0.0.1:$2/v1 --model spark --prose500f --max-tokens 1000 --seed 1 --split $SP --transcripts $TR --out runs/student/sparkf$1-$P > logs/sparkf_$1_$P.out 2>&1
    log "$1 $P gen $((SECONDS-t0)) s"
    python3 eval/judge_prose_tx.py --candidate runs/student/sparkf$1-$P --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out $O/txf_$1-$P.json 2>&1 | tail -n 1 | sed "s/^/$1 $P /" >> $R
  done; kill $SV; wait $SV 2>/dev/null; }
arm 4B 8750; arm 1.7B 8751; log "SPARK FULL DONE"
