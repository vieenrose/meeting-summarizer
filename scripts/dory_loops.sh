#!/usr/bin/env bash
# 2026-11-06 Dory1.0-4B Q5_K_M zero-shot 500F, no thinking, seed 1: loops 2/3/4 (last_loop KV) on MS-dev 10 + q12 + ali20, Haiku judge, per-arm wall time. GPU1, after the degradation test. Usage: dory_loops.sh <pid to wait for>.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
D=/media/big-disk-2/dory; BIN=$D/llama.cpp-dory/build-cuda/bin; export LD_LIBRARY_PATH=$BIN; R=reports/dory_loops.txt; O=reports/dory; mkdir -p $O
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
while kill -0 $1 2>/dev/null; do sleep 30; done; log start
SPL=("msdev data/split_msdev.json data/moneyshow/transcripts" "q12 data/split_rt_quick12.json data/v2/transcripts" "ali20 data/split_ali20.json data/alimeeting/transcripts")
arm() { # loops port
  CUDA_VISIBLE_DEVICES=1 $BIN/llama-server -m $D/dory-q5km.gguf --jinja -ngl 999 -c 98304 --no-context-shift --reasoning off --override-kv "dory.num_loops=int:$1,dory.recurrent_kv_cache_mode=str:last_loop" --port $2 > logs/doryl_$1.log 2>&1 & local SV=$!
  until curl -sf localhost:$2/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "l$1 server died"; return 1; }; done
  for S in "${SPL[@]}"; do read P SP TR <<< "$S"; local t0=$SECONDS
    python3 eval/onepass_summary.py --url http://127.0.0.1:$2/v1 --model dory --prose500f --max-tokens 1000 --seed 1 --split $SP --transcripts $TR --out runs/student/doryl$1-$P > logs/doryl_$1_$P.out 2>&1
    log "l$1 $P gen $((SECONDS-t0)) s, gpu1 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i 1)"
    python3 eval/judge_prose_tx.py --candidate runs/student/doryl$1-$P --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out $O/txl_$1-$P.json 2>&1 | tail -n 1 | sed "s/^/l$1 $P /" >> $R
  done; kill $SV; wait $SV 2>/dev/null; }
arm 2 8740; arm 4 8741; arm 3 8742; log "DORY LOOPS DONE"
