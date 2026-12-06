#!/usr/bin/env bash
# 2026-11-06 Dory1.0-4B Q5_K_M zero-shot 500F, no thinking, 1 vs 2 loops (last_loop KV), seed 1, on sel-ms/ali/ivod + synth dev + COSCUP; Haiku judge as lfm3_s2k.sh. GPU1 only, one arm after the other, once the GPU1 judge loop ends. Usage: dory_eval.sh <pid of GPU1 judge loop> <pid of GPU1 q38 server>.
cd /home/luigi/meeting-summarizer; export VIBEVOICE_PLUGIN=$HOME/.cache/ms-tools/stub PYTHONPATH=$HOME/.cache/ms-tools/stub
D=/media/big-disk-2/dory; BIN=$D/llama.cpp-dory/build-cuda/bin; export LD_LIBRARY_PATH=$BIN; R=reports/dory_eval.txt; O=reports/dory; mkdir -p $O
log() { echo "$(date +%m-%d\ %H:%M) $*" | tee -a $R; }
while kill -0 $1 2>/dev/null; do sleep 20; done; kill $2; while kill -0 $2 2>/dev/null; do sleep 2; done; log start
SPL=("sel-ms reports/p500sel/sel_ms.json data/moneyshow/transcripts" "sel-ali reports/p500sel/sel_ali.json data/alimeeting/transcripts" "sel-ivod reports/p500sel/sel_ivod.json data/v2/transcripts" "syn data/split_synthdev.json data/synth_dev/tx_all" "cos data/split_coscup4.json data/synth_dev/tx_all")
arm() { # loops gpu port
  CUDA_VISIBLE_DEVICES=$2 $BIN/llama-server -m $D/dory-q5km.gguf --jinja -ngl 999 -c 98304 --no-context-shift --reasoning off --override-kv "dory.num_loops=int:$1,dory.recurrent_kv_cache_mode=str:last_loop" --port $3 > logs/dory_l$1.log 2>&1 & local SV=$!
  until curl -sf localhost:$3/v1/models >/dev/null; do sleep 3; kill -0 $SV 2>/dev/null || { log "l$1 server died"; return 1; }; done
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed -n $(($2+1))p | sed "s/^/l$1 loaded vram /" >> $R
  for S in "${SPL[@]}"; do read P SP TR <<< "$S"
    python3 eval/onepass_summary.py --url http://127.0.0.1:$3/v1 --model dory --prose500f --max-tokens 1000 --seed 1 --split $SP --transcripts $TR --out runs/student/dory-l$1-$P > logs/dory_l$1_$P.out 2>&1
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed -n $(($2+1))p | sed "s/^/l$1 $P vram /" >> $R
    python3 eval/judge_prose_tx.py --candidate runs/student/dory-l$1-$P --judge-url haiku --judge-model haiku --parallel 4 --retrieve-uncited --split $SP --transcripts $TR --out $O/tx_l$1-$P.json 2>&1 | tail -n 1 | sed "s/^/l$1 $P /" >> $R
  done; kill $SV; wait $SV 2>/dev/null; }
arm 1 1 8710; arm 2 1 8711; log "DORY DONE"
