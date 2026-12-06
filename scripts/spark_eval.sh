#!/usr/bin/env bash
# 2026-11-06 Spark-X2.6 1.7B and 4B official Q4_K_M, zero-shot 500F, no thinking, seed 1; same splits and Haiku judge as dory_eval.sh. GPU1, alongside Dory.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
D=/media/big-disk-2/spark; BIN=$HOME/llama.cpp-lfm3/build-cuda/bin; R=reports/spark_eval.txt; O=reports/spark; mkdir -p $O $D
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
SPL=("sel-ms reports/p500sel/sel_ms.json data/moneyshow/transcripts" "sel-ali reports/p500sel/sel_ali.json data/alimeeting/transcripts" "sel-ivod reports/p500sel/sel_ivod.json data/v2/transcripts" "syn data/split_synthdev.json data/synth_dev/tx_all" "cos data/split_coscup4.json data/synth_dev/tx_all")
arm() { # size port
  local G=$D/Spark-X2.6-$1-Q4_K_M.gguf
  [ -s $G ] || curl -sfL -o $G.part https://huggingface.co/XHToken/Spark-X2.6-$1-GGUF/resolve/main/Spark-X2.6-$1-Q4_K_M.gguf && [ -s $G.part ] && mv $G.part $G
  [ -s $G ] || { log "$1 download failed"; return 1; }
  CUDA_VISIBLE_DEVICES=1 $BIN/llama-server -m $G --jinja -ngl 999 -c 98304 --no-context-shift --reasoning off --port $2 > logs/spark_$1.log 2>&1 & local SV=$!
  until curl -sf localhost:$2/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "$1 server died"; return 1; }; done
  log "$1 loaded"
  for S in "${SPL[@]}"; do read P SP TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$2/v1 --model spark --prose500f --max-tokens 1000 --seed 1 --split $SP --transcripts $TR --out runs/student/spark$1-$P > logs/spark_$1_$P.out 2>&1
    python3 eval/judge_prose_tx.py --candidate runs/student/spark$1-$P --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out $O/tx_$1-$P.json 2>&1 | tail -n 1 | sed "s/^/$1 $P /" >> $R
  done; nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 1 | sed "s/^/$1 gpu1 used (with Dory) /" >> $R; kill $SV; wait $SV 2>/dev/null; }
arm 1.7B 8730; arm 4B 8731; log "SPARK DONE"
